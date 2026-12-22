use super::{
    format_reqwest_error, map_http_error, merge_reasoning, send_with_retry, split_think_tags,
    LlmError, LlmRequest, LlmResponse, Role,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};

const ANTHROPIC_VERSION: &str = "2023-06-01";

#[derive(Serialize)]
struct AnthropicRequest {
    model: String,
    max_tokens: u32,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    messages: Vec<AnthropicMessage>,
}

#[derive(Serialize)]
struct AnthropicMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct AnthropicResponse {
    #[serde(default)]
    content: Vec<AnthropicBlock>,
    usage: Option<AnthropicUsage>,
}

#[derive(Deserialize)]
struct AnthropicBlock {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    thinking: String,
}

#[derive(Deserialize)]
struct AnthropicUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
}

#[derive(Deserialize)]
struct AnthropicModelsList {
    #[serde(default)]
    data: Vec<AnthropicModelEntry>,
}

#[derive(Deserialize)]
struct AnthropicModelEntry {
    id: String,
    #[serde(default)]
    created_at: String,
}

fn clean_anthropic_base(base_url: &str) -> &str {
    let trimmed = base_url.trim().trim_end_matches('/');
    trimmed.strip_suffix("/v1").unwrap_or(trimmed)
}

/// Queries Anthropic's `GET /v1/models` endpoint to find the newest model ID in the
/// requested family (`"opus"`, `"sonnet"`, or `"haiku"`). Returns `None` if unreachable.
pub async fn discover_latest_model(
    http: &Client,
    base_url: &str,
    api_key: &str,
    family: &str,
) -> Option<String> {
    let clean = clean_anthropic_base(base_url);
    let url = format!("{clean}/v1/models");
    let resp = tokio::time::timeout(
        std::time::Duration::from_secs(6),
        http.get(&url)
            .header("x-api-key", api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .send(),
    )
    .await
    .ok()?
    .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let parsed: AnthropicModelsList = resp.json().await.ok()?;
    let prefix = format!("claude-{}-", family.to_lowercase());
    let mut matches: Vec<AnthropicModelEntry> = parsed
        .data
        .into_iter()
        .filter(|m| m.id.to_lowercase().starts_with(&prefix))
        .collect();
    if matches.is_empty() {
        return None;
    }
    // Prefer newest created_at, tie-breaking by descending model ID
    matches.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| b.id.cmp(&a.id))
    });
    matches.into_iter().next().map(|m| m.id)
}

pub async fn complete(
    http: &Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    req: &LlmRequest,
) -> Result<LlmResponse, LlmError> {
    let clean = clean_anthropic_base(base_url);
    let url = format!("{clean}/v1/messages");

    let messages = req
        .messages
        .iter()
        .map(|turn| AnthropicMessage {
            role: match turn.role {
                Role::User => "user".to_string(),
                Role::Assistant => "assistant".to_string(),
            },
            content: turn.content.clone(),
        })
        .collect();

    let payload = AnthropicRequest {
        model: model.to_string(),
        max_tokens: req.max_output_tokens,
        temperature: req.temperature,
        system: if req.system_prompt.trim().is_empty() {
            None
        } else {
            Some(req.system_prompt.clone())
        },
        messages,
    };

    let resp = send_with_retry(|| {
        http.post(&url)
            .header("x-api-key", api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&payload)
    })
    .await?;

    let status = resp.status().as_u16();
    let body = resp
        .text()
        .await
        .map_err(|e| LlmError::Network(format_reqwest_error(&e)))?;

    if status >= 400 {
        return Err(map_http_error("anthropic", model, status, &body));
    }

    let parsed: AnthropicResponse =
        serde_json::from_str(&body).map_err(|e| LlmError::ProviderError {
            provider: "anthropic".to_string(),
            status,
            message: format!("Failed to parse Anthropic JSON: {e}"),
        })?;

    let mut text_blocks = Vec::new();
    let mut thinking_blocks = Vec::new();
    for b in parsed.content {
        match b.kind.as_str() {
            "text" if !b.text.trim().is_empty() => text_blocks.push(b.text),
            "thinking" if !b.thinking.trim().is_empty() => thinking_blocks.push(b.thinking),
            _ => {}
        }
    }

    let raw_text = text_blocks.join("\n");
    let (text, inline_think) = split_think_tags(&raw_text);
    let native_thinking = if thinking_blocks.is_empty() {
        None
    } else {
        Some(thinking_blocks.join("\n\n"))
    };
    let reasoning = merge_reasoning(native_thinking, inline_think);

    if text.is_empty() {
        return Err(LlmError::EmptyResponse {
            provider: "anthropic".to_string(),
        });
    }

    let (prompt_tokens, completion_tokens, total_tokens) = match parsed.usage {
        Some(u) => (
            u.input_tokens,
            u.output_tokens,
            u.input_tokens.saturating_add(u.output_tokens),
        ),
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
