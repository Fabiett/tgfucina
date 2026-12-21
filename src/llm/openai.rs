use super::{
    format_reqwest_error, map_http_error, send_with_retry, LlmError, LlmRequest, LlmResponse, Role,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Serialize)]
struct OpenAiRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    temperature: f32,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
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
}

#[derive(Deserialize)]
struct OpenAiChoiceMessage {
    content: Option<String>,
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

pub async fn complete(
    http: &Client,
    provider_name: &str,
    base_url: &str,
    api_key: &str,
    model: &str,
    req: &LlmRequest,
    is_openrouter: bool,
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

    let mut payload = OpenAiRequest {
        model: model.to_string(),
        messages,
        temperature: req.temperature,
        max_tokens: req.max_output_tokens,
        response_format: if req.json_mode {
            Some(ResponseFormat {
                kind: "json_object".to_string(),
            })
        } else {
            None
        },
    };

    let (mut status, mut body) = send_chat_request(http, &url, api_key, is_openrouter, &payload).await?;

    // Some OpenAI-compatible endpoints / open-weight models reject `response_format: json_object`.
    // Retry once without `response_format` when HTTP 400 mentions it.
    if status == 400
        && payload.response_format.is_some()
        && body.to_lowercase().contains("response_format")
    {
        tracing::warn!(
            provider = provider_name,
            model,
            "Provider rejected response_format=json_object; retrying without response_format"
        );
        payload.response_format = None;
        let retry = send_chat_request(http, &url, api_key, is_openrouter, &payload).await?;
        status = retry.0;
        body = retry.1;
    }

    if status >= 400 {
        return Err(map_http_error(provider_name, model, status, &body));
    }

    let parsed: OpenAiResponse =
        serde_json::from_str(&body).map_err(|e| LlmError::ProviderError {
            provider: provider_name.to_string(),
            status,
            message: format!("Failed to parse OpenAI-compatible JSON: {e}"),
        })?;

    let text = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message)
        .and_then(|m| m.content)
        .unwrap_or_default()
        .trim()
        .to_string();

    if text.is_empty() {
        return Err(LlmError::EmptyResponse {
            provider: provider_name.to_string(),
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
        prompt_tokens,
        completion_tokens,
        total_tokens,
    })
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
