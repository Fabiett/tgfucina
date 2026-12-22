use anyhow::{bail, Context, Result};
use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;
use zeroize::Zeroize;

/// Wrapper around a secret string (API key / API hash) that zeroes memory on drop
/// and never reveals its value in Debug output.
#[derive(Clone, Zeroize)]
#[zeroize(drop)]
pub struct SecretString(String);

impl SecretString {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    pub fn expose(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.trim().is_empty()
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretString([REDACTED])")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    Json,
    Pretty,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub tg_api_id: i32,
    pub tg_api_hash: SecretString,
    pub tg_session_path: PathBuf,
    pub database_url: String,
    pub sandbox_db_dir: PathBuf,
    pub script_db_max_mb: usize,
    pub harness_max_attempts: usize,
    pub llm_provider: String,
    pub llm_model: String,
    pub llm_api_key: SecretString,
    pub llm_base_url: Option<String>,
    pub llm_reasoning_effort: Option<String>,
    /// Optional secondary Anthropic configuration (Tier 2 Script Engineer).
    pub anthropic_api_key: Option<SecretString>,
    pub anthropic_model: String,
    pub anthropic_sonnet_model: Option<String>,
    pub anthropic_haiku_model: Option<String>,
    pub anthropic_base_url: Option<String>,
    /// Control Bot (Threaded DM Interface) token & optional explicit owner ID override.
    pub control_bot_token: Option<SecretString>,
    pub control_bot_owner_id: Option<i64>,
    /// Optional Worker Bots seeded from env (`WORKER_BOTS=games:TOKEN1,news:TOKEN2`).
    pub worker_bots_env: Vec<(String, SecretString)>,
    /// Web search backend for `.ask web` (SearXNG primary, optional Brave/Tavily, DuckDuckGo Lite fallback).
    pub searxng_url: Option<String>,
    pub brave_search_api_key: Option<SecretString>,
    pub tavily_api_key: Option<SecretString>,
    /// Elevated safeguard ceilings for `userbot:active` scripts.
    pub userbot_active_global_rate_limit_per_hour: i64,
    pub userbot_active_default_cooldown_secs: i64,
    pub dashboard_bind: SocketAddr,
    pub dashboard_public_url: Option<String>,
    pub admin_user_ids: Vec<i64>,
    pub script_memory_limit_mb: usize,
    pub script_hook_timeout_secs: u64,
    pub script_job_timeout_secs: u64,
    pub script_max_concurrent: usize,
    pub script_max_writes_per_run: usize,
    pub script_daily_llm_call_limit: i64,
    pub tg_write_rate_limit_per_min: u32,
    pub http_force_ipv4: bool,
    pub log_format: LogFormat,
}

impl Config {
    pub fn is_admin(&self, telegram_user_id: i64) -> bool {
        self.admin_user_ids.contains(&telegram_user_id)
    }

    pub fn script_memory_limit_bytes(&self) -> usize {
        self.script_memory_limit_mb * 1024 * 1024
    }

    pub fn from_env() -> Result<Self> {
        let tg_api_id_raw = std::env::var("TG_API_ID")
            .context("TG_API_ID environment variable is required (from https://my.telegram.org)")?;
        let tg_api_id: i32 = tg_api_id_raw
            .trim()
            .parse()
            .with_context(|| format!("Invalid integer for TG_API_ID: {tg_api_id_raw}"))?;
        if tg_api_id <= 0 {
            bail!("TG_API_ID must be a positive integer");
        }

        let tg_api_hash = std::env::var("TG_API_HASH")
            .context("TG_API_HASH environment variable is required (from https://my.telegram.org)")?;
        if tg_api_hash.trim().is_empty() {
            bail!("TG_API_HASH must not be empty");
        }

        let tg_session_path = PathBuf::from(
            std::env::var("TG_SESSION_PATH")
                .unwrap_or_else(|_| "/data/tgfucina.session".to_string()),
        );

        let database_url = std::env::var("DATABASE_URL")
            .unwrap_or_else(|_| "sqlite:///data/tgfucina.db?mode=rwc".to_string());

        let sandbox_db_dir = match std::env::var("SANDBOX_DB_DIR") {
            Ok(v) if !v.trim().is_empty() => PathBuf::from(v.trim()),
            _ => derive_sandbox_db_dir(&database_url),
        };
        let script_db_max_mb = env_parse("SCRIPT_DB_MAX_MB", 4usize)?.clamp(1, 32);
        let harness_max_attempts = env_parse("HARNESS_MAX_ATTEMPTS", 3usize)?.clamp(1, 6);

        let llm_provider = std::env::var("LLM_PROVIDER")
            .unwrap_or_else(|_| "gemini".to_string())
            .trim()
            .to_lowercase();

        let llm_model = std::env::var("LLM_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_model_for_provider(&llm_provider).to_string());

        let llm_api_key = std::env::var("LLM_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                if matches!(
                    llm_provider.as_str(),
                    "hetzner" | "hetzner_inference" | "hetzner-inference"
                ) {
                    std::env::var("HETZNER_INFERENCE_TOKEN")
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                } else {
                    None
                }
            })
            .unwrap_or_default();

        let llm_base_url = std::env::var("LLM_BASE_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());

        let llm_reasoning_effort = match std::env::var("LLM_REASONING_EFFORT") {
            Ok(v) => {
                let t = v.trim().to_lowercase();
                if t.is_empty() || t == "default" || t == "auto" {
                    default_reasoning_effort_for_provider(&llm_provider)
                } else if t == "none" || t == "off" {
                    None
                } else {
                    Some(t)
                }
            }
            Err(_) => default_reasoning_effort_for_provider(&llm_provider),
        };

        let anthropic_api_key = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(SecretString::new);
        let anthropic_model = std::env::var("ANTHROPIC_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "opus-latest".to_string());
        let anthropic_sonnet_model = std::env::var("ANTHROPIC_SONNET_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let anthropic_haiku_model = std::env::var("ANTHROPIC_HAIKU_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let anthropic_base_url = std::env::var("ANTHROPIC_BASE_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());

        let control_bot_token = std::env::var("CONTROL_BOT_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(SecretString::new);
        let control_bot_owner_id = match std::env::var("CONTROL_BOT_OWNER_ID") {
            Ok(v) if !v.trim().is_empty() => Some(
                v.trim()
                    .parse::<i64>()
                    .with_context(|| format!("Invalid integer for CONTROL_BOT_OWNER_ID: {v}"))?,
            ),
            _ => None,
        };
        let worker_bots_env = parse_worker_bots_env(
            &std::env::var("WORKER_BOTS").unwrap_or_default(),
        )?;

        let searxng_url = std::env::var("SEARXNG_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        let brave_search_api_key = std::env::var("BRAVE_SEARCH_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(SecretString::new);
        let tavily_api_key = std::env::var("TAVILY_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(SecretString::new);

        let userbot_active_global_rate_limit_per_hour =
            env_parse("USERBOT_ACTIVE_GLOBAL_RATE_LIMIT_PER_HOUR", 60i64)?.clamp(5, 500);
        let userbot_active_default_cooldown_secs =
            env_parse("USERBOT_ACTIVE_DEFAULT_COOLDOWN_SECS", 5i64)?.clamp(1, 300);

        let dashboard_bind_str =
            std::env::var("DASHBOARD_BIND").unwrap_or_else(|_| "0.0.0.0:8080".to_string());
        let dashboard_bind: SocketAddr = dashboard_bind_str
            .parse()
            .with_context(|| format!("Invalid DASHBOARD_BIND address: {dashboard_bind_str}"))?;

        let dashboard_public_url = std::env::var("DASHBOARD_PUBLIC_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let admin_user_ids = parse_admin_ids_from_env()?;

        let script_memory_limit_mb = env_parse("SCRIPT_MEMORY_LIMIT_MB", 16usize)?.clamp(4, 64);
        let script_hook_timeout_secs = env_parse("SCRIPT_HOOK_TIMEOUT_SECS", 5u64)?.clamp(1, 30);
        let script_job_timeout_secs = env_parse("SCRIPT_JOB_TIMEOUT_SECS", 30u64)?.clamp(1, 120);
        let script_max_concurrent = env_parse("SCRIPT_MAX_CONCURRENT", 4usize)?.clamp(1, 16);
        let script_max_writes_per_run = env_parse("SCRIPT_MAX_WRITES_PER_RUN", 5usize)?.clamp(1, 25);
        let script_daily_llm_call_limit =
            env_parse("SCRIPT_DAILY_LLM_CALL_LIMIT", 20i64)?.clamp(0, 500);
        let tg_write_rate_limit_per_min =
            env_parse("TG_WRITE_RATE_LIMIT_PER_MIN", 20u32)?.clamp(1, 60);

        let http_force_ipv4 = !matches!(
            std::env::var("HTTP_FORCE_IPV4")
                .unwrap_or_else(|_| "true".to_string())
                .trim()
                .to_lowercase()
                .as_str(),
            "0" | "false" | "no"
        );

        let log_format = match std::env::var("LOG_FORMAT")
            .unwrap_or_else(|_| "json".to_string())
            .to_lowercase()
            .as_str()
        {
            "pretty" => LogFormat::Pretty,
            _ => LogFormat::Json,
        };

        Ok(Self {
            tg_api_id,
            tg_api_hash: SecretString::new(tg_api_hash.trim().to_string()),
            tg_session_path,
            database_url,
            sandbox_db_dir,
            script_db_max_mb,
            harness_max_attempts,
            llm_provider,
            llm_model,
            llm_api_key: SecretString::new(llm_api_key),
            llm_base_url,
            llm_reasoning_effort,
            anthropic_api_key,
            anthropic_model,
            anthropic_sonnet_model,
            anthropic_haiku_model,
            anthropic_base_url,
            control_bot_token,
            control_bot_owner_id,
            worker_bots_env,
            searxng_url,
            brave_search_api_key,
            tavily_api_key,
            userbot_active_global_rate_limit_per_hour,
            userbot_active_default_cooldown_secs,
            dashboard_bind,
            dashboard_public_url,
            admin_user_ids,
            script_memory_limit_mb,
            script_hook_timeout_secs,
            script_job_timeout_secs,
            script_max_concurrent,
            script_max_writes_per_run,
            script_daily_llm_call_limit,
            tg_write_rate_limit_per_min,
            http_force_ipv4,
            log_format,
        })
    }

    /// Creates a test configuration with safe defaults.
    #[cfg(test)]
    pub fn test_default() -> Self {
        Self {
            tg_api_id: 12345,
            tg_api_hash: SecretString::new("testhash".to_string()),
            tg_session_path: PathBuf::from("/tmp/tgfucina_test.session"),
            database_url: "sqlite::memory:".to_string(),
            sandbox_db_dir: PathBuf::from("/tmp/tgfucina_test_sandboxes"),
            script_db_max_mb: 4,
            harness_max_attempts: 3,
            llm_provider: "gemini".to_string(),
            llm_model: "gemini-2.5-flash".to_string(),
            llm_api_key: SecretString::new("test-key".to_string()),
            llm_base_url: None,
            llm_reasoning_effort: None,
            anthropic_api_key: None,
            anthropic_model: "opus-latest".to_string(),
            anthropic_sonnet_model: None,
            anthropic_haiku_model: None,
            anthropic_base_url: None,
            control_bot_token: None,
            control_bot_owner_id: None,
            worker_bots_env: vec![],
            searxng_url: None,
            brave_search_api_key: None,
            tavily_api_key: None,
            userbot_active_global_rate_limit_per_hour: 60,
            userbot_active_default_cooldown_secs: 5,
            dashboard_bind: "127.0.0.1:0".parse().unwrap(),
            dashboard_public_url: None,
            admin_user_ids: vec![],
            script_memory_limit_mb: 16,
            script_hook_timeout_secs: 5,
            script_job_timeout_secs: 15,
            script_max_concurrent: 4,
            script_max_writes_per_run: 5,
            script_daily_llm_call_limit: 20,
            tg_write_rate_limit_per_min: 20,
            http_force_ipv4: true,
            log_format: LogFormat::Pretty,
        }
    }
}

pub fn derive_sandbox_db_dir(database_url: &str) -> PathBuf {
    if database_url.contains(":memory:") {
        return PathBuf::from("/tmp/tgfucina_sandboxes");
    }
    let stripped = database_url
        .strip_prefix("sqlite://")
        .or_else(|| database_url.strip_prefix("sqlite:"))
        .unwrap_or(database_url);
    let path_part = stripped.split('?').next().unwrap_or(stripped);
    let p = PathBuf::from(path_part);
    match p.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join("sandboxes"),
        _ => PathBuf::from("./data/sandboxes"),
    }
}

pub fn default_reasoning_effort_for_provider(provider: &str) -> Option<String> {
    match provider.trim().to_lowercase().as_str() {
        "hetzner" | "hetzner_inference" | "hetzner-inference" => Some("low".to_string()),
        _ => None,
    }
}

pub fn default_model_for_provider(provider: &str) -> &'static str {
    match provider.trim().to_lowercase().as_str() {
        "openai" | "gpt" => "gpt-4o-mini",
        "anthropic" | "claude" => "claude-sonnet-4-20250514",
        "openrouter" => "google/gemini-2.5-flash",
        "hetzner" | "hetzner_inference" | "hetzner-inference" => "zai-org/GLM-5.3-Flash",
        "openai_compat" | "openai-compat" | "compat" | "custom" => "gpt-4o-mini",
        _ => "gemini-2.5-flash",
    }
}

fn parse_admin_ids_from_env() -> Result<Vec<i64>> {
    let mut raw = Vec::new();
    if let Ok(v) = std::env::var("ADMIN_USER_ID") {
        if !v.trim().is_empty() {
            raw.push(v);
        }
    }
    if let Ok(v) = std::env::var("ADMIN_USER_IDS") {
        if !v.trim().is_empty() {
            raw.push(v);
        }
    }
    parse_admin_ids(&raw.join(","))
}

pub fn parse_admin_ids(raw: &str) -> Result<Vec<i64>> {
    let mut ids = Vec::new();
    for part in raw.split(|c: char| c == ',' || c.is_whitespace()) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let id: i64 = trimmed
            .parse()
            .with_context(|| format!("Invalid Telegram numeric ID in ADMIN_USER_ID(S): {trimmed}"))?;
        if id <= 0 {
            bail!("ADMIN_USER_ID(S) entries must be positive Telegram user IDs, got {id}");
        }
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

fn parse_worker_bots_env(raw: &str) -> Result<Vec<(String, SecretString)>> {
    let mut out = Vec::new();
    for entry in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let Some((alias_raw, token_raw)) = entry.split_once(':') else {
            bail!("Invalid WORKER_BOTS entry (expected alias:token)");
        };
        let alias = alias_raw.trim().to_lowercase();
        let token = token_raw.trim();
        if alias.is_empty()
            || !alias
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            bail!("Invalid worker bot alias '{alias}' (allowed: a-z, 0-9, _, -)");
        }
        if token.is_empty() {
            bail!("Empty token for worker bot alias '{alias}'");
        }
        out.push((alias, SecretString::new(token.to_string())));
    }
    Ok(out)
}

fn env_parse<T: std::str::FromStr>(name: &str, default: T) -> Result<T>
where
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    match std::env::var(name) {
        Ok(val) if !val.trim().is_empty() => val
            .trim()
            .parse::<T>()
            .map_err(|e| anyhow::anyhow!("Invalid value for {name}: {e}")),
        _ => Ok(default),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_string_redacts_debug() {
        let secret = SecretString::new("super-secret-token".into());
        assert_eq!(format!("{secret:?}"), "SecretString([REDACTED])");
        assert_eq!(secret.expose(), "super-secret-token");
    }

    #[test]
    fn parses_admin_ids() {
        assert_eq!(parse_admin_ids("").unwrap(), Vec::<i64>::new());
        assert_eq!(parse_admin_ids("123, 456, 123").unwrap(), vec![123, 456]);
        assert!(parse_admin_ids("-5").is_err());
        assert!(parse_admin_ids("abc").is_err());
    }
}
