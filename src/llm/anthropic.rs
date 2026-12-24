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
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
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

/// Newer Claude models (4.7+ and 5.x+, e.g. `claude-opus-4-7`, `claude-opus-5-6`)
/// deprecated the `temperature` parameter and reject requests that include it with HTTP 400.
fn supports_temperature(model: &str) -> bool {
    let lower = model.trim().to_lowercase();
    let Some(rest) = lower.strip_prefix("claude-") else {
        return true;
    };
    let tokens: Vec<&str> = rest
        .split(['-', '.'])
        .filter(|t| !t.is_empty())
        .collect();
    // Find the first numeric version token (skipping family names like "opus", "sonnet", "haiku").
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.len() <= 2 && tok.bytes().all(|b| b.is_ascii_digit()) {
            let Ok(major) = tok.parse::<u32>() else {
                continue;
            };
            let minor = tokens
                .get(idx + 1)
                .filter(|next| next.len() <= 2 && next.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|next| next.parse::<u32>().ok())
                .unwrap_or(0);
            return (major, minor) < (4, 7);
        }
    }
    true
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

    let mut payload = AnthropicRequest {
        model: model.to_string(),
        max_tokens: req.max_output_tokens,
        temperature: supports_temperature(model).then(|| req.temperature.clamp(0.0, 1.0)),
        system: if req.system_prompt.trim().is_empty() {
            None
        } else {
            Some(req.system_prompt.clone())
        },
        messages,
    };

    let (mut status, mut body) = send_messages_request(http, &url, api_key, &payload).await?;

    // Fallback if a model/alias rejects `temperature` (e.g. deprecated sampling parameter) with HTTP 400
    if status == 400
        && payload.temperature.is_some()
        && body.to_lowercase().contains("temperature")
    {
        tracing::warn!(
            provider = "anthropic",
            model,
            "Anthropic rejected `temperature` for this model; retrying without it"
        );
        payload.temperature = None;
        let retry = send_messages_request(http, &url, api_key, &payload).await?;
        status = retry.0;
        body = retry.1;
    }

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

async fn send_messages_request(
    http: &Client,
    url: &str,
    api_key: &str,
    payload: &AnthropicRequest,
) -> Result<(u16, String), LlmError> {
    let resp = send_with_retry(|| {
        http.post(url)
            .header("x-api-key", api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(payload)
    })
    .await?;

    let status = resp.status().as_u16();
    let body = resp
        .text()
        .await
        .map_err(|e| LlmError::Network(format_reqwest_error(&e)))?;
    Ok((status, body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ChatTurn;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    #[test]
    fn detects_models_that_deprecate_temperature() {
        assert!(!supports_temperature("claude-opus-5-6"));
        assert!(!supports_temperature("claude-opus-4-7"));
        assert!(!supports_temperature("claude-opus-4-7-20260401"));
        assert!(!supports_temperature("claude-opus-4.7"));
        assert!(!supports_temperature("claude-sonnet-5-5"));
        assert!(!supports_temperature("claude-haiku-5-0"));
        assert!(!supports_temperature("claude-5-opus"));

        assert!(supports_temperature("claude-opus-4-6"));
        assert!(supports_temperature("claude-sonnet-4-6"));
        assert!(supports_temperature("claude-haiku-4-5"));
        assert!(supports_temperature("claude-sonnet-4-20250514"));
        assert!(supports_temperature("claude-3-7-sonnet-20250219"));
        assert!(supports_temperature("claude-3-5-sonnet-20241022"));
    }

    #[tokio::test]
    async fn omits_temperature_proactively_for_claude_opus_5_6() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(|req: &Request| {
                let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                if body.get("temperature").is_some() {
                    ResponseTemplate::new(400).set_body_string(
                        r#"{"type":"error","error":{"type":"invalid_request_error","message":"`temperature` is deprecated for this model."}}"#,
                    )
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "content": [{ "type": "text", "text": "ok-without-temp" }],
                        "usage": { "input_tokens": 5, "output_tokens": 4 }
                    }))
                }
            })
            .expect(1)
            .mount(&server)
            .await;

        let http = Client::new();
        let resp = complete(
            &http,
            &server.uri(),
            "sk-ant-test",
            "claude-opus-5-6",
            &LlmRequest {
                system_prompt: "sys".into(),
                messages: vec![ChatTurn {
                    role: Role::User,
                    content: "hi".into(),
                }],
                temperature: 0.2,
                max_output_tokens: 128,
                json_mode: false,
            },
        )
        .await
        .unwrap();

        assert_eq!(resp.text, "ok-without-temp");
    }

    #[tokio::test]
    async fn retries_without_temperature_on_400_for_unknown_model_alias() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(|req: &Request| {
                let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                if body.get("temperature").is_some() {
                    ResponseTemplate::new(400).set_body_string(
                        r#"{"type":"error","error":{"type":"invalid_request_error","message":"`temperature` is deprecated for this model."}}"#,
                    )
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "content": [{ "type": "text", "text": "recovered-without-temp" }],
                        "usage": { "input_tokens": 5, "output_tokens": 4 }
                    }))
                }
            })
            .expect(2)
            .mount(&server)
            .await;

        let http = Client::new();
        let resp = complete(
            &http,
            &server.uri(),
            "sk-ant-test",
            "claude-custom-alias",
            &LlmRequest {
                system_prompt: "sys".into(),
                messages: vec![ChatTurn {
                    role: Role::User,
                    content: "hi".into(),
                }],
                temperature: 0.2,
                max_output_tokens: 128,
                json_mode: false,
            },
        )
        .await
        .unwrap();

        assert_eq!(resp.text, "recovered-without-temp");
    }
}
