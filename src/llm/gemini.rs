use super::{
    format_reqwest_error, map_http_error, merge_reasoning, send_with_retry, split_think_tags,
    LlmError, LlmRequest, LlmResponse, Role,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiRequest {
    system_instruction: Option<GeminiContent>,
    contents: Vec<GeminiContent>,
    generation_config: GeminiGenerationConfig,
}

#[derive(Serialize)]
struct GeminiContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    parts: Vec<GeminiPart>,
}

#[derive(Serialize)]
struct GeminiPart {
    text: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiThinkingConfig {
    include_thoughts: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiGenerationConfig {
    temperature: f32,
    max_output_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_config: Option<GeminiThinkingConfig>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    usage_metadata: Option<GeminiUsageMetadata>,
}

#[derive(Deserialize)]
struct GeminiCandidate {
    content: Option<GeminiResponseContent>,
}

#[derive(Deserialize)]
struct GeminiResponseContent {
    #[serde(default)]
    parts: Vec<GeminiResponsePart>,
}

#[derive(Deserialize)]
struct GeminiResponsePart {
    #[serde(default)]
    text: String,
    #[serde(default)]
    thought: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiUsageMetadata {
    #[serde(default)]
    prompt_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    #[serde(default)]
    thoughts_token_count: u64,
    #[serde(default)]
    total_token_count: u64,
}

pub async fn complete(
    http: &Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    req: &LlmRequest,
) -> Result<LlmResponse, LlmError> {
    let url = format!("{base_url}/v1beta/models/{model}:generateContent");

    let contents = req
        .messages
        .iter()
        .map(|turn| GeminiContent {
            role: Some(match turn.role {
                Role::User => "user".to_string(),
                Role::Assistant => "model".to_string(),
            }),
            parts: vec![GeminiPart {
                text: turn.content.clone(),
            }],
        })
        .collect();

    let model_lower = model.to_lowercase();
    let supports_thoughts = model_lower.contains("2.5")
        || model_lower.contains("thinking")
        || model_lower.contains("gemini-3");

    let mut payload = GeminiRequest {
        system_instruction: if req.system_prompt.trim().is_empty() {
            None
        } else {
            Some(GeminiContent {
                role: None,
                parts: vec![GeminiPart {
                    text: req.system_prompt.clone(),
                }],
            })
        },
        contents,
        generation_config: GeminiGenerationConfig {
            temperature: req.temperature,
            max_output_tokens: req.max_output_tokens,
            response_mime_type: if req.json_mode {
                Some("application/json".to_string())
            } else {
                None
            },
            thinking_config: if supports_thoughts {
                Some(GeminiThinkingConfig {
                    include_thoughts: true,
                })
            } else {
                None
            },
        },
    };

    let resp = send_with_retry(|| {
        http.post(&url)
            .header("x-goog-api-key", api_key)
            .json(&payload)
    })
    .await?;

    let mut status = resp.status().as_u16();
    let mut body = resp
        .text()
        .await
        .map_err(|e| LlmError::Network(format_reqwest_error(&e)))?;

    if status == 400
        && payload.generation_config.thinking_config.is_some()
        && body.to_lowercase().contains("thinking")
    {
        payload.generation_config.thinking_config = None;
        let retry_resp = send_with_retry(|| {
            http.post(&url)
                .header("x-goog-api-key", api_key)
                .json(&payload)
        })
        .await?;
        status = retry_resp.status().as_u16();
        body = retry_resp
            .text()
            .await
            .map_err(|e| LlmError::Network(format_reqwest_error(&e)))?;
    }

    if status >= 400 {
        return Err(map_http_error("gemini", model, status, &body));
    }

    let parsed: GeminiResponse =
        serde_json::from_str(&body).map_err(|e| LlmError::ProviderError {
            provider: "gemini".to_string(),
            status,
            message: format!("Failed to parse Gemini JSON: {e}"),
        })?;

    let mut answer_parts = Vec::new();
    let mut thought_parts = Vec::new();
    if let Some(parts) = parsed
        .candidates
        .into_iter()
        .next()
        .and_then(|c| c.content)
        .map(|c| c.parts)
    {
        for p in parts {
            if p.text.trim().is_empty() {
                continue;
            }
            if p.thought {
                thought_parts.push(p.text);
            } else {
                answer_parts.push(p.text);
            }
        }
    }

    let raw_text = answer_parts.join("\n");
    let (text, inline_think) = split_think_tags(&raw_text);
    let native_thoughts = if thought_parts.is_empty() {
        None
    } else {
        Some(thought_parts.join("\n\n"))
    };
    let reasoning = merge_reasoning(native_thoughts, inline_think);

    if text.is_empty() {
        return Err(LlmError::EmptyResponse {
            provider: "gemini".to_string(),
        });
    }

    let (prompt_tokens, completion_tokens, total_tokens) = match parsed.usage_metadata {
        Some(u) => {
            let comp = u.candidates_token_count.saturating_add(u.thoughts_token_count);
            let total = if u.total_token_count > 0 {
                u.total_token_count
            } else {
                u.prompt_token_count.saturating_add(comp)
            };
            (u.prompt_token_count, comp, total)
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
