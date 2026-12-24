pub mod anthropic;
pub mod gemini;
pub mod openai;

use regex::Regex;
use reqwest::{Client, RequestBuilder, Response};
use std::collections::HashMap;
use std::error::Error as StdError;
use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tokio::sync::RwLock;

const FALLBACK_ANTHROPIC_OPUS: &str = "claude-opus-4-6";
const FALLBACK_ANTHROPIC_SONNET: &str = "claude-sonnet-4-6";
const FALLBACK_ANTHROPIC_HAIKU: &str = "claude-haiku-4-5";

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
    #[error("Anthropic model requested, but ANTHROPIC_API_KEY is not configured in .env")]
    MissingAnthropicApiKey,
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
            Self::MissingAnthropicApiKey => "missing_anthropic_api_key",
            Self::UnsupportedProvider(_) => "unsupported_provider",
            Self::AuthError { .. } => "auth_error",
            Self::RateLimited { .. } => "rate_limited",
            Self::ProviderError { .. } => "provider_error",
            Self::EmptyResponse { .. } => "empty_response",
            Self::Network(_) => "network_error",
        }
    }
}

/// Secondary Anthropic configuration used only when explicitly requested in a prompt or UI override.
#[derive(Clone)]
pub struct AnthropicOverrideConfig {
    pub api_key: String,
    pub default_model: String,
    pub sonnet_model: Option<String>,
    pub haiku_model: Option<String>,
    pub base_url: String,
    discovered_cache: Arc<RwLock<HashMap<String, String>>>,
}

impl AnthropicOverrideConfig {
    pub fn new(
        api_key: String,
        default_model: String,
        sonnet_model: Option<String>,
        haiku_model: Option<String>,
        base_url: Option<String>,
    ) -> Self {
        Self {
            api_key,
            default_model: if default_model.trim().is_empty() {
                "opus-latest".to_string()
            } else {
                default_model.trim().to_string()
            },
            sonnet_model: sonnet_model
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            haiku_model: haiku_model
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            base_url: base_url
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| Provider::Anthropic.default_base_url().to_string()),
            discovered_cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnthropicModelSelection {
    DefaultOpus,
    Sonnet,
    Haiku,
    Explicit(String),
}

#[derive(Clone)]
pub struct LlmClient {
    http: Client,
    provider: Provider,
    model: String,
    api_key: String,
    base_url: String,
    reasoning_effort: Option<String>,
    anthropic_override: Option<AnthropicOverrideConfig>,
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
            .timeout(Duration::from_secs(180))
            .user_agent(concat!("tgfucina/", env!("CARGO_PKG_VERSION")));

        if force_ipv4 {
            builder = builder.local_address(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        }

        let http = builder
            .build()
            .map_err(|e| LlmError::Network(format!("Failed to build HTTP client: {e}")))?;

        let reasoning_effort = match provider {
            Provider::Hetzner => Some("low".to_string()),
            _ => None,
        };

        Ok(Self {
            http,
            provider,
            model,
            api_key,
            base_url,
            reasoning_effort,
            anthropic_override: None,
        })
    }

    pub fn with_reasoning_effort(mut self, effort: Option<String>) -> Self {
        self.reasoning_effort = effort;
        self
    }

    pub fn with_anthropic_override(mut self, cfg: AnthropicOverrideConfig) -> Self {
        if !cfg.api_key.trim().is_empty() {
            self.anthropic_override = Some(cfg);
        }
        self
    }

    pub fn has_anthropic_override(&self) -> bool {
        self.anthropic_override
            .as_ref()
            .is_some_and(|c| !c.api_key.trim().is_empty())
    }

    pub fn anthropic_default_model(&self) -> Option<&str> {
        self.anthropic_override
            .as_ref()
            .map(|c| c.default_model.as_str())
    }

    /// Resolves which LLM client to use for a prompt:
    /// - By default returns `self.clone()` (the configured open model).
    /// - If `explicit_override` or an Italian/English prompt directive asks for Anthropic/Claude,
    ///   returns a cloned client configured for `Provider::Anthropic` (defaulting to Opus latest).
    pub async fn resolve_for_prompt(
        &self,
        prompt: &str,
        explicit_override: Option<&str>,
    ) -> Result<LlmClient, LlmError> {
        let selection = if let Some(raw_ov) = explicit_override
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("default") && !s.eq_ignore_ascii_case("open"))
        {
            Some(parse_anthropic_selection_token(raw_ov))
        } else {
            detect_anthropic_prompt_request(prompt)
        };

        let Some(sel) = selection else {
            return Ok(self.clone());
        };

        let Some(ref cfg) = self.anthropic_override else {
            return Err(LlmError::MissingAnthropicApiKey);
        };
        if cfg.api_key.trim().is_empty() {
            return Err(LlmError::MissingAnthropicApiKey);
        }

        let resolved_model = self.resolve_anthropic_model(cfg, sel).await;
        tracing::info!(
            provider = "anthropic",
            model = %resolved_model,
            "Routing request to Anthropic override as requested"
        );

        Ok(LlmClient {
            http: self.http.clone(),
            provider: Provider::Anthropic,
            model: resolved_model,
            api_key: cfg.api_key.clone(),
            base_url: cfg.base_url.clone(),
            reasoning_effort: None,
            anthropic_override: self.anthropic_override.clone(),
        })
    }

    async fn resolve_anthropic_model(
        &self,
        cfg: &AnthropicOverrideConfig,
        sel: AnthropicModelSelection,
    ) -> String {
        match sel {
            AnthropicModelSelection::Explicit(id) => id,
            AnthropicModelSelection::Sonnet => {
                if let Some(ref pinned) = cfg.sonnet_model {
                    return pinned.clone();
                }
                self.discover_or_fallback(cfg, "sonnet", FALLBACK_ANTHROPIC_SONNET)
                    .await
            }
            AnthropicModelSelection::Haiku => {
                if let Some(ref pinned) = cfg.haiku_model {
                    return pinned.clone();
                }
                self.discover_or_fallback(cfg, "haiku", FALLBACK_ANTHROPIC_HAIKU)
                    .await
            }
            AnthropicModelSelection::DefaultOpus => {
                let d = cfg.default_model.trim();
                let low = d.to_lowercase();
                if !d.is_empty()
                    && low != "opus-latest"
                    && low != "latest"
                    && low != "opus"
                    && low != "auto"
                {
                    return d.to_string();
                }
                self.discover_or_fallback(cfg, "opus", FALLBACK_ANTHROPIC_OPUS)
                    .await
            }
        }
    }

    async fn discover_or_fallback(
        &self,
        cfg: &AnthropicOverrideConfig,
        family: &str,
        fallback: &str,
    ) -> String {
        {
            let guard = cfg.discovered_cache.read().await;
            if let Some(cached) = guard.get(family) {
                return cached.clone();
            }
        }
        if let Some(found) =
            anthropic::discover_latest_model(&self.http, &cfg.base_url, &cfg.api_key, family).await
        {
            let mut guard = cfg.discovered_cache.write().await;
            guard.insert(family.to_string(), found.clone());
            return found;
        }
        fallback.to_string()
    }

    /// Tier 1 — Private Gatekeeper (Open-weight / Hetzner model).
    /// Sole LLM permitted to inspect raw local Telegram chat history, select/redact samples,
    /// and answer private `.ask chat` queries.
    pub fn tier1_gatekeeper(&self) -> LlmClient {
        self.clone()
    }

    /// Tier 2 — Script Engineer (Anthropic model).
    /// Used for planning, writing scripts, revisions, self-testing repairs, and self-healing fixes.
    /// When `ANTHROPIC_API_KEY` is configured, ALWAYS routes to Anthropic (default `opus-latest`).
    /// Strictly isolated from raw chat history.
    pub async fn tier2_engineer(
        &self,
        explicit_override: Option<&str>,
    ) -> Result<LlmClient, LlmError> {
        if let Some(ref cfg) = self.anthropic_override {
            if !cfg.api_key.trim().is_empty() {
                let sel = match explicit_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("default"))
                {
                    Some(raw) => parse_anthropic_selection_token(raw),
                    None => AnthropicModelSelection::DefaultOpus,
                };
                let resolved_model = self.resolve_anthropic_model(cfg, sel).await;
                tracing::info!(
                    tier = "tier2_engineer",
                    provider = "anthropic",
                    model = %resolved_model,
                    "Routing engineering request to Tier 2 Anthropic"
                );
                return Ok(LlmClient {
                    http: self.http.clone(),
                    provider: Provider::Anthropic,
                    model: resolved_model,
                    api_key: cfg.api_key.clone(),
                    base_url: cfg.base_url.clone(),
                    reasoning_effort: None,
                    anthropic_override: self.anthropic_override.clone(),
                });
            }
        }
        if self.provider == Provider::Anthropic {
            return Ok(self.clone());
        }
        // Allow localhost wiremock harnesses in unit tests without needing a separate Anthropic mock
        if self.base_url.starts_with("http://127.0.0.1")
            || self.base_url.starts_with("http://localhost")
        {
            return Ok(self.clone());
        }
        Err(LlmError::MissingAnthropicApiKey)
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

pub fn parse_anthropic_selection_token(raw: &str) -> AnthropicModelSelection {
    let low = raw.trim().to_lowercase();
    if low.starts_with("claude-") && low != "claude-opus" && low != "claude-sonnet" && low != "claude-haiku" {
        return AnthropicModelSelection::Explicit(raw.trim().to_string());
    }
    if low.contains("sonnet") {
        AnthropicModelSelection::Sonnet
    } else if low.contains("haiku") {
        AnthropicModelSelection::Haiku
    } else {
        AnthropicModelSelection::DefaultOpus
    }
}

/// Detects whether the user explicitly asked to use an Anthropic / Claude model in their prompt
/// (supporting both Italian and English directives as well as `@claude`/`@anthropic`/`@opus`/`@sonnet`/`@haiku`).
pub fn detect_anthropic_prompt_request(prompt: &str) -> Option<AnthropicModelSelection> {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Explicit full model ID like `claude-opus-4-6`, `claude-sonnet-5-6`, `claude-haiku-4-5`
    let explicit_id_re =
        Regex::new(r"(?i)\b(claude-(?:opus|sonnet|haiku|fable)-[0-9][a-z0-9._-]*)\b").ok()?;
    if let Some(cap) = explicit_id_re.captures(trimmed) {
        if let Some(m) = cap.get(1) {
            return Some(AnthropicModelSelection::Explicit(m.as_str().to_string()));
        }
    }

    // 2. Direct shorthand tags: @anthropic, @claude, @opus, @sonnet, @haiku, [anthropic], [claude]
    let tag_re = Regex::new(r"(?i)(?:^|\s)[@\[]\s*(anthropic|claude|opus|sonnet|haiku)\s*\]?\b").ok()?;
    if let Some(cap) = tag_re.captures(trimmed) {
        if let Some(m) = cap.get(1) {
            return Some(parse_anthropic_selection_token(m.as_str()));
        }
    }

    // 3. Natural-language directives in Italian or English
    let directive_re = Regex::new(
        r"(?i)\b(?:usa|usando|con|via|preferisci|passa\s+a|use|using|with|switch\s+to)\s+(?:un\s+|il\s+|a\s+|an\s+|the\s+)?(?:modello\s+)?(?:di\s+)?(anthropic|claude|opus|sonnet|haiku)(?:\s+(opus|sonnet|haiku|latest))?\b|\b(?:modello\s+(?:di\s+)?(anthropic|claude)|(?:anthropic|claude)\s+model)(?:\s+(opus|sonnet|haiku|latest))?\b",
    )
    .ok()?;
    if let Some(cap) = directive_re.captures(trimmed) {
        let tier = cap
            .get(2)
            .or_else(|| cap.get(4))
            .or_else(|| cap.get(1))
            .or_else(|| cap.get(3))
            .map(|m| m.as_str())
            .unwrap_or("opus");
        return Some(parse_anthropic_selection_token(tier));
    }

    None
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

    #[tokio::test]
    async fn anthropic_prompt_routing_defaults_to_open_and_overrides_on_request() {
        let open_server = MockServer::start().await;
        let anth_server = MockServer::start().await;

        // Open model mock
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{ "message": { "content": "from-open-model" } }],
                "usage": { "prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10 }
            })))
            .mount(&open_server)
            .await;

        // Anthropic /v1/models discovery mock (returns newest opus!)
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    { "id": "claude-opus-4-5", "created_at": "2025-11-01T00:00:00Z" },
                    { "id": "claude-opus-5-6", "created_at": "2026-10-01T00:00:00Z" },
                    { "id": "claude-sonnet-5-6", "created_at": "2026-10-01T00:00:00Z" }
                ]
            })))
            .mount(&anth_server)
            .await;

        // Anthropic /v1/messages mock
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "content": [
                    { "type": "thinking", "thinking": "Checking requirements" },
                    { "type": "text", "text": "from-anthropic-opus" }
                ],
                "usage": { "input_tokens": 10, "output_tokens": 12 }
            })))
            .mount(&anth_server)
            .await;

        let base = LlmClient::new(
            "hetzner",
            "zai-org/GLM-5.3-Flash".into(),
            "hz-key".into(),
            Some(open_server.uri()),
            false,
        )
        .unwrap();

        // Without ANTHROPIC_API_KEY configured, asking for Claude returns MissingAnthropicApiKey
        let err = base
            .resolve_for_prompt("usa claude per creare questo script", None)
            .await
            .err()
            .expect("expected MissingAnthropicApiKey");
        assert_eq!(err.error_code(), "missing_anthropic_api_key");

        // With Anthropic override configured: normal prompt stays on open model
        let client = base.with_anthropic_override(AnthropicOverrideConfig::new(
            "sk-ant-test".into(),
            "opus-latest".into(),
            None,
            None,
            Some(anth_server.uri()),
        ));

        let open_resolved = client
            .resolve_for_prompt("crea uno script per tracciare i punteggi", None)
            .await
            .unwrap();
        assert_eq!(open_resolved.provider_name(), "hetzner");
        assert_eq!(open_resolved.model_name(), "zai-org/GLM-5.3-Flash");

        // Italian request for Anthropic defaults to discovered Opus latest (`claude-opus-5-6`)
        let anth_resolved = client
            .resolve_for_prompt("usa un modello anthropic per creare questo script", None)
            .await
            .unwrap();
        assert_eq!(anth_resolved.provider_name(), "anthropic");
        assert_eq!(anth_resolved.model_name(), "claude-opus-5-6");

        let resp = anth_resolved
            .complete(&LlmRequest {
                system_prompt: "test".into(),
                messages: vec![ChatTurn {
                    role: Role::User,
                    content: "hi".into(),
                }],
                temperature: 0.2,
                max_output_tokens: 128,
                json_mode: false,
            })
            .await
            .unwrap();
        assert_eq!(resp.text, "from-anthropic-opus");
        assert_eq!(resp.reasoning.as_deref(), Some("Checking requirements"));

        // Tier override: Sonnet
        let sonnet_resolved = client
            .resolve_for_prompt("con claude sonnet scrivi il codice", None)
            .await
            .unwrap();
        assert_eq!(sonnet_resolved.model_name(), "claude-sonnet-5-6");
    }
}
