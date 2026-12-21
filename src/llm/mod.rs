pub mod anthropic;
pub mod gemini;
pub mod openai;

use reqwest::{Client, RequestBuilder, Response};
use std::error::Error as StdError;
use std::net::{IpAddr, Ipv4Addr};
use std::time::Duration;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Gemini,
    OpenAi,
    Anthropic,
    OpenRouter,
    Hetzner,
    OpenAiCompat,
}

impl Provider {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "gemini" | "google" => Some(Self::Gemini),
            "openai" | "gpt" => Some(Self::OpenAi),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "openrouter" => Some(Self::OpenRouter),
            "hetzner" | "hetzner_inference" | "hetzner-inference" => Some(Self::Hetzner),
            "openai_compat" | "openai-compat" | "compat" | "custom" => Some(Self::OpenAiCompat),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Gemini => "gemini",
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::OpenRouter => "openrouter",
            Self::Hetzner => "hetzner",
            Self::OpenAiCompat => "openai_compat",
        }
    }

    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::Gemini => "https://generativelanguage.googleapis.com",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com",
            Self::OpenRouter => "https://openrouter.ai/api/v1",
            Self::Hetzner => "https://inference.hetzner.com/v1",
            Self::OpenAiCompat => "http://127.0.0.1:11434/v1",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub role: Role,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct LlmRequest {
    pub system_prompt: String,
    pub messages: Vec<ChatTurn>,
    pub temperature: f32,
    pub max_output_tokens: u32,
    pub json_mode: bool,
}

#[derive(Debug, Clone)]
pub struct LlmResponse {
    pub text: String,
    /// Captured chain-of-thought / reasoning trace from native reasoning fields
    /// (`reasoning_content`, `<think>` blocks, Gemini `thought` parts, Anthropic `thinking` blocks).
    pub reasoning: Option<String>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("LLM API key is not configured (set LLM_API_KEY in .env)")]
    MissingApiKey,
    #[error("Unsupported LLM provider: {0}")]
    UnsupportedProvider(String),
    #[error("Provider {provider} authentication error (HTTP {status}): {message}")]
    AuthError {
        provider: String,
        status: u16,
        message: String,
    },
    #[error("Provider {provider} rate-limited (HTTP {status}): {message}")]
    RateLimited {
        provider: String,
        status: u16,
        message: String,
    },
    #[error("Provider {provider} error (HTTP {status}): {message}")]
    ProviderError {
        provider: String,
        status: u16,
        message: String,
    },
    #[error("Provider {provider} returned an empty response")]
    EmptyResponse { provider: String },
    #[error("Network error calling LLM provider: {0}")]
    Network(String),
}

impl LlmError {
    pub fn error_code(&self) -> &'static str {
        match self {
            Self::MissingApiKey => "missing_api_key",
            Self::UnsupportedProvider(_) => "unsupported_provider",
            Self::AuthError { .. } => "auth_error",
            Self::RateLimited { .. } => "rate_limited",
            Self::ProviderError { .. } => "provider_error",
            Self::EmptyResponse { .. } => "empty_response",
            Self::Network(_) => "network_error",
        }
    }
}

#[derive(Clone)]
pub struct LlmClient {
    http: Client,
    provider: Provider,
    model: String,
    api_key: String,
    base_url: String,
    reasoning_effort: Option<String>,
}

impl LlmClient {
    pub fn new(
        provider_str: &str,
        model: String,
        api_key: String,
        custom_base_url: Option<String>,
        force_ipv4: bool,
    ) -> Result<Self, LlmError> {
        let provider = Provider::parse(provider_str)
            .ok_or_else(|| LlmError::UnsupportedProvider(provider_str.to_string()))?;
        let base_url = custom_base_url
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim_end_matches('/').to_string())
            .unwrap_or_else(|| provider.default_base_url().to_string());

        let mut builder = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(120))
            .user_agent(concat!("tgfucina/", env!("CARGO_PKG_VERSION")));

        if force_ipv4 {
            builder = builder.local_address(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        }

        let http = builder
            .build()
            .map_err(|e| LlmError::Network(format!("Failed to build HTTP client: {e}")))?;

        let reasoning_effort = match provider {
            Provider::Hetzner => Some("medium".to_string()),
            _ => None,
        };

        Ok(Self {
            http,
            provider,
            model,
            api_key,
            base_url,
            reasoning_effort,
        })
    }

    pub fn with_reasoning_effort(mut self, effort: Option<String>) -> Self {
        self.reasoning_effort = effort;
        self
    }

    pub fn provider_name(&self) -> &'static str {
        self.provider.as_str()
    }

    pub fn model_name(&self) -> &str {
        &self.model
    }

    pub fn has_api_key(&self) -> bool {
        !self.api_key.trim().is_empty()
    }

    pub async fn complete(&self, req: &LlmRequest) -> Result<LlmResponse, LlmError> {
        if self.api_key.trim().is_empty() && self.provider != Provider::OpenAiCompat {
            return Err(LlmError::MissingApiKey);
        }
        match self.provider {
            Provider::Gemini => {
                gemini::complete(&self.http, &self.base_url, &self.api_key, &self.model, req).await
            }
            Provider::OpenAi => {
                openai::complete(
                    &self.http,
                    "openai",
                    &self.base_url,
                    &self.api_key,
                    &self.model,
                    req,
                    false,
                    self.reasoning_effort.as_deref(),
                )
                .await
            }
            Provider::OpenRouter => {
                openai::complete(
                    &self.http,
                    "openrouter",
                    &self.base_url,
                    &self.api_key,
                    &self.model,
                    req,
                    true,
                    self.reasoning_effort.as_deref(),
                )
                .await
            }
            Provider::Hetzner => {
                openai::complete(
                    &self.http,
                    "hetzner",
                    &self.base_url,
                    &self.api_key,
                    &self.model,
                    req,
                    false,
                    self.reasoning_effort.as_deref(),
                )
                .await
            }
            Provider::OpenAiCompat => {
                openai::complete(
                    &self.http,
                    "openai_compat",
                    &self.base_url,
                    &self.api_key,
                    &self.model,
                    req,
                    false,
                    self.reasoning_effort.as_deref(),
                )
                .await
            }
            Provider::Anthropic => {
                anthropic::complete(&self.http, &self.base_url, &self.api_key, &self.model, req)
                    .await
            }
        }
    }
}

pub(crate) async fn send_with_retry<F>(make_req: F) -> Result<Response, LlmError>
where
    F: Fn() -> RequestBuilder,
{
    let mut last_err = None;
    for attempt in 0..2 {
        match make_req().send().await {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if (status == 429 || status >= 500) && attempt == 0 {
                    tokio::time::sleep(Duration::from_millis(800)).await;
                    continue;
                }
                return Ok(resp);
            }
            Err(err) => {
                let timed_out = err.is_timeout();
                last_err = Some(err);
                // Do not blindly double-wait on a full request timeout
                if timed_out {
                    break;
                }
                if attempt == 0 {
                    tokio::time::sleep(Duration::from_millis(600)).await;
                }
            }
        }
    }
    Err(LlmError::Network(format_reqwest_error(
        last_err.as_ref().unwrap(),
    )))
}

pub(crate) fn format_reqwest_error(err: &reqwest::Error) -> String {
    let mut parts = vec![err.to_string()];
    let mut source = err.source();
    while let Some(s) = source {
        parts.push(s.to_string());
        source = s.source();
    }
    parts.join(": ")
}

pub(crate) fn split_think_tags(raw: &str) -> (String, Option<String>) {
    let mut cleaned = String::with_capacity(raw.len());
    let mut thoughts = Vec::new();
    let lower = raw.to_lowercase();
    let mut cursor = 0usize;

    while let Some(open_rel) = lower[cursor..].find("<think>") {
        let open_start = cursor + open_rel;
        cleaned.push_str(&raw[cursor..open_start]);
        let content_start = open_start + "<think>".len();
        if let Some(close_rel) = lower[content_start..].find("</think>") {
            let content_end = content_start + close_rel;
            let piece = raw[content_start..content_end].trim();
            if !piece.is_empty() {
                thoughts.push(piece.to_string());
            }
            cursor = content_end + "</think>".len();
        } else {
            let piece = raw[content_start..].trim();
            if !piece.is_empty() {
                thoughts.push(piece.to_string());
            }
            cursor = raw.len();
            break;
        }
    }
    cleaned.push_str(&raw[cursor..]);
    let reasoning = if thoughts.is_empty() {
        None
    } else {
        Some(thoughts.join("\n\n"))
    };
    (cleaned.trim().to_string(), reasoning)
}

pub(crate) fn merge_reasoning(a: Option<String>, b: Option<String>) -> Option<String> {
    match (
        a.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        b.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
    ) {
        (Some(x), Some(y)) if x == y => Some(x),
        (Some(x), Some(y)) => Some(format!("{x}\n\n{y}")),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

pub(crate) fn map_http_error(provider: &str, model: &str, status: u16, body: &str) -> LlmError {
    let snippet: String = body.chars().take(280).collect();
    let msg = format!("model={model}: {snippet}");
    match status {
        401 | 403 => LlmError::AuthError {
            provider: provider.to_string(),
            status,
            message: msg,
        },
        429 => LlmError::RateLimited {
            provider: provider.to_string(),
            status,
            message: msg,
        },
        _ => LlmError::ProviderError {
            provider: provider.to_string(),
            status,
            message: msg,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn parses_hetzner_provider_and_default_url() {
        let p = Provider::parse("hetzner").unwrap();
        assert_eq!(p, Provider::Hetzner);
        assert_eq!(p.as_str(), "hetzner");
        assert_eq!(p.default_base_url(), "https://inference.hetzner.com/v1");
        assert_eq!(Provider::parse("hetzner-inference"), Some(Provider::Hetzner));
    }

    #[tokio::test]
    async fn hetzner_provider_sends_bearer_token_and_falls_back_on_response_format() {
        let server = MockServer::start().await;

        // First call with reasoning_effort returns 400; client should gracefully retry without it
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer hz-secret"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_string(r#"{"error":{"message":"reasoning_effort unsupported"}}"#),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer hz-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{
                    "message": {
                        "reasoning_content": "Step 1: validate input.\nStep 2: return JSON.",
                        "content": "<think>Double-checking schema</think>\n{\"ok\":true}"
                    }
                }],
                "usage": { "prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18 }
            })))
            .mount(&server)
            .await;

        let client = LlmClient::new(
            "hetzner",
            "zai-org/GLM-5.3-Flash".into(),
            "hz-secret".into(),
            Some(server.uri()),
            false,
        )
        .unwrap();

        let resp = client
            .complete(&LlmRequest {
                system_prompt: "Return JSON".into(),
                messages: vec![ChatTurn {
                    role: Role::User,
                    content: "ping".into(),
                }],
                temperature: 0.2,
                max_output_tokens: 128,
                json_mode: true,
            })
            .await
            .unwrap();

        assert_eq!(resp.text, "{\"ok\":true}");
        let cot = resp.reasoning.unwrap();
        assert!(cot.contains("Step 1: validate input."));
        assert!(cot.contains("Double-checking schema"));
        assert_eq!(resp.total_tokens, 18);
    }

    #[tokio::test]
    async fn retries_with_higher_max_tokens_when_reasoning_exhausts_budget() {
        let server = MockServer::start().await;

        // First call exhausts max_tokens in reasoning and returns null content
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "content": null,
                        "reasoning": "Long chain of thought that hit the 1500 token cap..."
                    }
                }],
                "usage": { "prompt_tokens": 50, "completion_tokens": 1500, "total_tokens": 1550 }
            })))
            .up_to_n_times(1)
            .mount(&server)
            .await;

        // Second call with bumped max_tokens succeeds with both reasoning and content
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "{\"title\":\"Recovered\"}",
                        "reasoning": "Finished reasoning cleanly."
                    }
                }],
                "usage": { "prompt_tokens": 50, "completion_tokens": 2200, "total_tokens": 2250 }
            })))
            .mount(&server)
            .await;

        let client = LlmClient::new(
            "hetzner",
            "zai-org/GLM-5.3-Flash".into(),
            "hz-secret".into(),
            Some(server.uri()),
            false,
        )
        .unwrap();

        let resp = client
            .complete(&LlmRequest {
                system_prompt: "Return JSON".into(),
                messages: vec![ChatTurn {
                    role: Role::User,
                    content: "propose".into(),
                }],
                temperature: 0.3,
                max_output_tokens: 1500,
                json_mode: true,
            })
            .await
            .unwrap();

        assert_eq!(resp.text, "{\"title\":\"Recovered\"}");
        assert!(resp.reasoning.unwrap().contains("Finished reasoning cleanly."));
    }
}
