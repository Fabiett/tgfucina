use super::{
    format_reqwest_error, map_http_error, merge_reasoning, send_with_retry, split_think_tags,
    LlmError, LlmRequest, LlmResponse, Role,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Serialize)]
struct OpenAiRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
}

#[derive(Serialize)]
struct OpenAiMessage {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct OpenAiResponse {
    #[serde(default)]
    choices: Vec<OpenAiChoice>,
    usage: Option<OpenAiUsage>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: Option<OpenAiChoiceMessage>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiChoiceMessage {
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    #[serde(default)]
    total_tokens: u64,
}

#[allow(clippy::too_many_arguments)]
pub async fn complete(
    http: &Client,
    provider_name: &str,
    base_url: &str,
    api_key: &str,
    model: &str,
    req: &LlmRequest,
    is_openrouter: bool,
    reasoning_effort: Option<&str>,
) -> Result<LlmResponse, LlmError> {
    let url = format!("{base_url}/chat/completions");

    let mut messages = Vec::with_capacity(req.messages.len() + 1);
    if !req.system_prompt.trim().is_empty() {
        messages.push(OpenAiMessage {
            role: "system".to_string(),
            content: req.system_prompt.clone(),
        });
    }
    for turn in &req.messages {
        messages.push(OpenAiMessage {
            role: match turn.role {
                Role::User => "user".to_string(),
                Role::Assistant => "assistant".to_string(),
            },
            content: turn.content.clone(),
        });
    }

    // On Hetzner Inference (vLLM open-weight reasoning models like GLM-5.3-Flash),
    // combining `response_format: json_object` with thinking mode causes prolonged
    // constrained-decoding CoT loops. Our system prompts enforce JSON strictly and
    // `extract_json_object` handles plain or fenced JSON reliably.
    let use_json_response_format = req.json_mode && provider_name != "hetzner";

    let mut payload = OpenAiRequest {
        model: model.to_string(),
        messages,
        temperature: Some(req.temperature),
        max_tokens: req.max_output_tokens,
        response_format: if use_json_response_format {
            Some(ResponseFormat {
                kind: "json_object".to_string(),
            })
        } else {
            None
        },
        reasoning_effort: reasoning_effort.map(str::to_string),
    };

    let (mut status, mut body) = send_chat_request(http, &url, api_key, is_openrouter, &payload).await?;

    // Fallback if a provider rejects `response_format`, `reasoning_effort`, or `temperature` with HTTP 400
    if status == 400 {
        let lower = body.to_lowercase();
        let mut adjusted = false;
        if payload.response_format.is_some() && lower.contains("response_format") {
            payload.response_format = None;
            adjusted = true;
        }
        if payload.reasoning_effort.is_some() && lower.contains("reasoning_effort") {
            payload.reasoning_effort = None;
            adjusted = true;
        }
        if payload.temperature.is_some() && lower.contains("temperature") {
            payload.temperature = None;
            adjusted = true;
        }
        if adjusted {
            tracing::warn!(
                provider = provider_name,
                model,
                "Provider rejected optional request field (response_format/reasoning_effort/temperature); retrying without it"
            );
            let retry = send_chat_request(http, &url, api_key, is_openrouter, &payload).await?;
            status = retry.0;
            body = retry.1;
        }
    }

    if status >= 400 {
        return Err(map_http_error(provider_name, model, status, &body));
    }

    let mut parsed: OpenAiResponse =
        serde_json::from_str(&body).map_err(|e| LlmError::ProviderError {
            provider: provider_name.to_string(),
            status,
            message: format!("Failed to parse OpenAI-compatible JSON: {e}"),
        })?;

    let (mut text, mut reasoning, mut finish_reason) = extract_choice_parts(&parsed);

    // Thinking/reasoning models (e.g. Hetzner GLM-5.3-Flash, Qwen, DeepSeek) count
    // `reasoning_tokens` against `max_tokens`. If the model spent the entire token budget
    // on CoT leaving `content` empty (`finish_reason == "length"`), retry once with a
    // larger `max_tokens` cap so the final answer fits.
    if text.is_empty()
        && (finish_reason.as_deref() == Some("length") || reasoning.is_some())
        && payload.max_tokens < 16384
    {
        let bumped = (payload.max_tokens.saturating_mul(2)).clamp(4096, 16384);
        tracing::warn!(
            provider = provider_name,
            model,
            old_max_tokens = payload.max_tokens,
            new_max_tokens = bumped,
            finish_reason = ?finish_reason,
            reasoning_chars = reasoning.as_deref().map(str::len).unwrap_or(0),
            "Model returned empty content after reasoning; retrying with higher max_tokens"
        );
        payload.max_tokens = bumped;
        let retry = send_chat_request(http, &url, api_key, is_openrouter, &payload).await?;
        status = retry.0;
        body = retry.1;
        if status >= 400 {
            return Err(map_http_error(provider_name, model, status, &body));
        }
        parsed = serde_json::from_str(&body).map_err(|e| LlmError::ProviderError {
            provider: provider_name.to_string(),
            status,
            message: format!("Failed to parse OpenAI-compatible JSON on retry: {e}"),
        })?;
        let extracted = extract_choice_parts(&parsed);
        text = extracted.0;
        reasoning = merge_reasoning(reasoning, extracted.1);
        finish_reason = extracted.2;
    }

    if text.is_empty() {
        tracing::warn!(
            provider = provider_name,
            model,
            finish_reason = ?finish_reason,
            reasoning_chars = reasoning.as_deref().map(str::len).unwrap_or(0),
            "Provider returned empty content even after retry"
        );
        return Err(LlmError::ProviderError {
            provider: provider_name.to_string(),
            status,
            message: format!(
                "model={model} returned empty content (finish_reason={:?}, reasoning_chars={})",
                finish_reason,
                reasoning.as_deref().map(str::len).unwrap_or(0)
            ),
        });
    }

    let (prompt_tokens, completion_tokens, total_tokens) = match parsed.usage {
        Some(u) => {
            let total = if u.total_tokens > 0 {
                u.total_tokens
            } else {
                u.prompt_tokens.saturating_add(u.completion_tokens)
            };
            (u.prompt_tokens, u.completion_tokens, total)
        }
        None => (0, 0, 0),
    };

    Ok(LlmResponse {
        text,
        reasoning,
        prompt_tokens,
        completion_tokens,
        total_tokens,
    })
}

fn extract_choice_parts(parsed: &OpenAiResponse) -> (String, Option<String>, Option<String>) {
    let Some(choice) = parsed.choices.first() else {
        return (String::new(), None, None);
    };
    let finish_reason = choice.finish_reason.clone();
    let (raw_content, native_reasoning) = match &choice.message {
        Some(m) => (
            m.content.clone().unwrap_or_default(),
            merge_reasoning(m.reasoning_content.clone(), m.reasoning.clone()),
        ),
        None => (String::new(), None),
    };
    let (text, inline_think) = split_think_tags(&raw_content);
    let reasoning = merge_reasoning(native_reasoning, inline_think);
    (text, reasoning, finish_reason)
}

async fn send_chat_request(
    http: &Client,
    url: &str,
    api_key: &str,
    is_openrouter: bool,
    payload: &OpenAiRequest,
) -> Result<(u16, String), LlmError> {
    let resp = send_with_retry(|| {
        let mut builder = http.post(url).json(payload);
        if !api_key.trim().is_empty() {
            builder = builder.bearer_auth(api_key);
        }
        if is_openrouter {
            builder = builder.header("X-Title", "tgfucina MTProto Scripting Toolkit");
        }
        builder
    })
    .await?;

    let status = resp.status().as_u16();
    let body = resp
        .text()
        .await
        .map_err(|e| LlmError::Network(format_reqwest_error(&e)))?;
    Ok((status, body))
}
