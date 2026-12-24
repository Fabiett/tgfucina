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
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    stop_details: Option<serde_json::Value>,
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

    let supports_temp = supports_temperature(model);
    // Claude 4.7+/5.x+ models use adaptive thinking whose tokens count toward `max_tokens`
    // (and support up to 128k output tokens). Give large code/plan requests enough headroom
    // so thinking + full JSON output do not hit `max_tokens`.
    let initial_max_tokens = if !supports_temp && req.max_output_tokens >= 4096 {
        req.max_output_tokens.max(16384)
    } else {
        req.max_output_tokens
    };

    let mut payload = AnthropicRequest {
        model: model.to_string(),
        max_tokens: initial_max_tokens,
        temperature: supports_temp.then(|| req.temperature.clamp(0.0, 1.0)),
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

    let mut parsed: AnthropicResponse =
        serde_json::from_str(&body).map_err(|e| LlmError::ProviderError {
            provider: "anthropic".to_string(),
            status,
            message: format!("Failed to parse Anthropic JSON: {e}"),
        })?;

    if parsed.stop_reason.as_deref() == Some("refusal") {
        let detail_str = parsed
            .stop_details
            .as_ref()
            .map(|v| v.to_string())
            .unwrap_or_else(|| "no details".to_string());
        tracing::warn!(
            provider = "anthropic",
            model,
            stop_details = %detail_str,
            "Anthropic refused request"
        );
        return Err(LlmError::ProviderError {
            provider: "anthropic".to_string(),
            status,
            message: format!("model={model} refused request (stop_reason=refusal): {detail_str}"),
        });
    }

    let (mut text, mut reasoning) = extract_anthropic_parts(&parsed);

    // Adaptive thinking models (e.g. Claude Opus 5.6) count thinking tokens toward `max_tokens`.
    // If `max_tokens` was exhausted before any text block was emitted, retry once with a higher cap.
    if text.is_empty()
        && parsed.stop_reason.as_deref() == Some("max_tokens")
        && payload.max_tokens < 32768
    {
        let bumped = (payload.max_tokens.saturating_mul(2)).clamp(16384, 32768);
        tracing::warn!(
            provider = "anthropic",
            model,
            old_max_tokens = payload.max_tokens,
            new_max_tokens = bumped,
            "Anthropic exhausted max_tokens before emitting text; retrying with higher max_tokens"
        );
        payload.max_tokens = bumped;
        let retry = send_messages_request(http, &url, api_key, &payload).await?;
        status = retry.0;
        body = retry.1;
        if status >= 400 {
            return Err(map_http_error("anthropic", model, status, &body));
        }
        parsed = serde_json::from_str(&body).map_err(|e| LlmError::ProviderError {
            provider: "anthropic".to_string(),
            status,
            message: format!("Failed to parse Anthropic JSON on retry: {e}"),
        })?;
        let extracted = extract_anthropic_parts(&parsed);
        text = extracted.0;
        reasoning = merge_reasoning(reasoning, extracted.1);
    }

    if text.is_empty() {
        tracing::warn!(
            provider = "anthropic",
            model,
            stop_reason = ?parsed.stop_reason,
            blocks = parsed.content.len(),
            "Anthropic returned empty text content"
        );
        if let Some(reason) = parsed.stop_reason.as_deref() {
            return Err(LlmError::ProviderError {
                provider: "anthropic".to_string(),
                status,
                message: format!(
                    "model={model} returned empty text (stop_reason={reason}, blocks={})",
                    parsed.content.len()
                ),
            });
        }
        return Err(LlmError::EmptyResponse {
            provider: "anthropic".to_string(),
        });
    }

    if parsed.stop_reason.as_deref() == Some("max_tokens") {
        tracing::warn!(
            provider = "anthropic",
            model,
            max_tokens = payload.max_tokens,
            output_tokens = parsed.usage.as_ref().map(|u| u.output_tokens).unwrap_or(0),
            "Anthropic response hit max_tokens; output may be truncated"
        );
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

fn extract_anthropic_parts(parsed: &AnthropicResponse) -> (String, Option<String>) {
    let mut text_blocks = Vec::new();
    let mut thinking_blocks = Vec::new();
    for b in &parsed.content {
        match b.kind.as_str() {
            "text" if !b.text.trim().is_empty() => text_blocks.push(b.text.as_str()),
            "thinking" if !b.thinking.trim().is_empty() => thinking_blocks.push(b.thinking.as_str()),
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
    (text, reasoning)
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

    #[tokio::test]
    async fn surfaces_refusal_details_instead_of_opaque_empty_response() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "content": [],
                "stop_reason": "refusal",
                "stop_details": { "type": "refusal", "category": "reasoning_extraction" },
                "usage": { "input_tokens": 100, "output_tokens": 0 }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let http = Client::new();
        let err = complete(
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
        .unwrap_err();

        assert_eq!(err.error_code(), "provider_error");
        let msg = err.to_string();
        assert!(msg.contains("refusal"));
        assert!(msg.contains("reasoning_extraction"));
    }

    #[tokio::test]
    async fn retries_with_higher_max_tokens_when_thinking_exhausts_budget() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(|req: &Request| {
                let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                let mt = body["max_tokens"].as_u64().unwrap_or(0);
                if mt < 16384 {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "content": [{ "type": "thinking", "thinking": "" }],
                        "stop_reason": "max_tokens",
                        "usage": { "input_tokens": 50, "output_tokens": mt }
                    }))
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "content": [{ "type": "text", "text": "{\"ok\":true}" }],
                        "stop_reason": "end_turn",
                        "usage": { "input_tokens": 50, "output_tokens": 12 }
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
            "claude-opus-5-6",
            &LlmRequest {
                system_prompt: "sys".into(),
                messages: vec![ChatTurn {
                    role: Role::User,
                    content: "hi".into(),
                }],
                temperature: 0.2,
                max_output_tokens: 1024,
                json_mode: true,
            },
        )
        .await
        .unwrap();

        assert_eq!(resp.text, "{\"ok\":true}");
    }
}
