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
    OpenAiCompat,
}

impl Provider {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "gemini" | "google" => Some(Self::Gemini),
            "openai" | "gpt" => Some(Self::OpenAi),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "openrouter" => Some(Self::OpenRouter),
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
            Self::OpenAiCompat => "openai_compat",
        }
    }

    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::Gemini => "https://generativelanguage.googleapis.com",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com",
            Self::OpenRouter => "https://openrouter.ai/api/v1",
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
            .timeout(Duration::from_secs(90))
            .user_agent(concat!("tgfucina/", env!("CARGO_PKG_VERSION")));

        if force_ipv4 {
            builder = builder.local_address(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        }

        let http = builder
            .build()
            .map_err(|e| LlmError::Network(format!("Failed to build HTTP client: {e}")))?;

        Ok(Self {
            http,
            provider,
            model,
            api_key,
            base_url,
        })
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
                last_err = Some(err);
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
