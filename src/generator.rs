use crate::db::{Db, NewLlmUsage, NewScript, ScriptRow, ScriptUpdate};
use crate::llm::{ChatTurn, LlmClient, LlmRequest, Role};
use crate::sandbox::capabilities::parse_capabilities;
use crate::sandbox::validate_script;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use cron::Schedule;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::str::FromStr;
use std::time::Instant;

const GENERATOR_SYSTEM_PROMPT: &str = r#"You are tgfucina, an expert JavaScript engineer generating sandboxed Telegram MTProto userbot scripts for QuickJS (ES2020).

You MUST reply with ONLY a valid JSON object matching this exact schema (no markdown fences, no commentary outside JSON):
{
  "name": "short-kebab-slug",
  "description": "One concise sentence describing what this script does.",
  "trigger_kind": "one_shot" | "on_message" | "cron" | "hybrid",
  "cron_expr": "optional 5-field UTC cron like '0 9 * * 1' (required for cron/hybrid, null otherwise)",
  "match_regex": "optional regex pre-filter on message text for on_message/hybrid, or null",
  "capabilities": ["read_history", "send_message", "react", "delete_message", "kv_storage", "llm_call"],
  "code": "JavaScript source defining the required async entrypoint function(s)"
}

ENTRYPOINT RULES:
- trigger_kind = "one_shot": MUST define `async function run(ctx) { ... }`
- trigger_kind = "on_message": MUST define `async function onMessage(ctx) { ... }`
- trigger_kind = "cron": MUST define `async function onSchedule(ctx) { ... }`
- trigger_kind = "hybrid": MUST define BOTH `async function onMessage(ctx)` AND `async function onSchedule(ctx)`
- Do NOT use `export` or `import`; define top-level functions directly.

SANDBOX RUNTIME API (all host calls are async and already locked to the script's approved chat_id & thread_id):
- `ctx`: `{ script_id, script_name, chat_id, thread_id, dry_run, now_iso, now_unix, message? }`
  where `message` (present in `onMessage`) is:
  `{ id, chat_id, thread_id, sender_id, sender_name, sender_username, sender_is_bot, text, date_unix, outgoing, reply_to_msg_id, reactions: [{ emoji, count }] }`
- `tg` (NEVER pass chat_id; scope is enforced by host):
  - `await tg.getMessages({ limit?, offsetId?, minId?, sinceHours?, sinceUnix? })` -> array of message objects (requires `read_history`)
  - `await tg.searchMessages(query, limit?)` -> array of message objects (requires `read_history`)
  - `await tg.sendMessage(htmlText, { parseMode?: "html"|"plain", replyTo?: msgId, silent?: bool })` -> `{ messageId, simulated }` (requires `send_message`)
  - `await tg.editMessage(msgId, htmlText, { parseMode?: "html"|"plain" })` -> `{ ok, simulated }` (requires `send_message`)
  - `await tg.deleteMessage(msgId)` -> `{ ok, simulated }` (requires `delete_message`)
  - `await tg.react(msgId, emoji)` -> `{ ok, simulated }` (requires `react`)
- `kv` (namespaced to this script; requires `kv_storage`):
  - `await kv.get(key)` -> parsed JSON value or null
  - `await kv.set(key, value)` -> true
  - `await kv.delete(key)` -> boolean
  - `await kv.list(prefix?)` -> array of `{ key, value }`
  - `await kv.incr(key, delta?)` -> new number
- `llm` (ONLY include `llm_call` capability if the user explicitly needs AI summarization/classification/generation at runtime; calls are logged & budgeted):
  - `await llm.complete(prompt, { systemPrompt?, maxTokens?, temperature?, jsonMode? })` -> `{ text, tokens, simulated }`
- `log` / `console`: `log.info(...)`, `log.warn(...)`, `log.error(...)`
- `escapeHtml(str)`: escapes `&`, `<`, `>` for Telegram HTML (`<b>`, `<i>`, `<code>`, `<pre>`, `<blockquote>`).

SAFETY & QUALITY RULES:
1. Principle of least privilege: request ONLY the minimum capabilities strictly needed.
2. NEVER request `delete_message` unless the user explicitly asks to delete messages.
3. NEVER request `llm_call` unless the task genuinely requires runtime LLM intelligence (e.g., summarizing or classifying messages); prefer pure deterministic JS whenever possible.
4. Always escape user-supplied names/text with `escapeHtml(...)` before embedding in HTML messages.
5. In `onMessage`, ignore `ctx.message.outgoing` if needed to avoid self-trigger loops.
6. Handle empty results gracefully without throwing.
"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedSpec {
    pub name: String,
    pub description: String,
    pub trigger_kind: String,
    #[serde(default)]
    pub cron_expr: Option<String>,
    #[serde(default)]
    pub match_regex: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    pub code: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateResult {
    pub script: ScriptRow,
    pub warnings: Vec<String>,
    pub repaired: bool,
}

/// Normalizes 5-field Unix cron (`min hour dom month dow`) or 6/7-field cron into the format
/// required by the `cron` crate, validating it and returning the canonical expression.
pub fn normalize_and_validate_cron(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let fields: Vec<&str> = trimmed.split_whitespace().collect();
    let candidate = match fields.len() {
        5 => format!("0 {trimmed}"),
        6 | 7 => trimmed.to_string(),
        n => bail!("Invalid cron expression '{trimmed}': expected 5 or 6 fields, got {n}"),
    };
    Schedule::from_str(&candidate)
        .with_context(|| format!("Invalid cron expression '{trimmed}'"))?;
    Ok(candidate)
}

/// Computes the next UTC occurrence for a validated cron expression.
pub fn next_cron_occurrence(cron_expr: &str) -> Result<DateTime<Utc>> {
    let normalized = normalize_and_validate_cron(cron_expr)?;
    let schedule = Schedule::from_str(&normalized)?;
    schedule
        .upcoming(Utc)
        .next()
        .ok_or_else(|| anyhow!("Cron expression '{cron_expr}' has no upcoming occurrences"))
}

pub async fn generate_new_script(
    db: &Db,
    llm: &LlmClient,
    chat_id: i64,
    thread_id: Option<i64>,
    prompt: &str,
    default_max_writes: usize,
) -> Result<GenerateResult> {
    let chat_meta = db.get_chat(chat_id).await?;
    let topic_meta = match thread_id {
        Some(tid) => db.get_topic(chat_id, tid).await?,
        None => None,
    };

    let scope_desc = format!(
        "Target chat: {} (chat_id={})\nTarget thread/topic: {}",
        chat_meta
            .as_ref()
            .map(|c| format!("{} [{}]", c.title, c.chat_type))
            .unwrap_or_else(|| format!("chat_id={chat_id}")),
        chat_id,
        match (thread_id, topic_meta.as_ref()) {
            (Some(tid), Some(t)) => format!("{} (thread_id={tid})", t.title),
            (Some(0), None) => "General (thread_id=0)".to_string(),
            (Some(tid), None) => format!("thread_id={tid}"),
            (None, _) => "Entire chat (all threads)".to_string(),
        }
    );

    let user_msg = format!("{scope_desc}\n\nUser instruction:\n{prompt}");
    let (spec, repaired) = synthesize_with_repair(db, llm, "script_generate", None, user_msg).await?;

    let caps_set = parse_capabilities(&spec.capabilities)?;
    let warnings = crate::sandbox::capabilities::capability_warnings(&caps_set);
    let canonical_caps: Vec<String> = caps_set.iter().map(|c| c.as_str().to_string()).collect();

    let script = db
        .create_script(&NewScript {
            name: sanitize_name(&spec.name),
            description: spec.description.trim().to_string(),
            prompt: prompt.trim().to_string(),
            code: spec.code,
            chat_id,
            thread_id,
            trigger_kind: spec.trigger_kind,
            cron_expr: spec.cron_expr,
            match_regex: spec.match_regex,
            capabilities: canonical_caps,
            max_writes_per_run: default_max_writes as i64,
        })
        .await?;

    Ok(GenerateResult {
        script,
        warnings,
        repaired,
    })
}

pub async fn revise_existing_script(
    db: &Db,
    llm: &LlmClient,
    script_id: i64,
    instruction: &str,
) -> Result<GenerateResult> {
    let existing = db
        .get_script(script_id)
        .await?
        .with_context(|| format!("Script #{script_id} not found"))?;
    let recent_runs = db.list_script_runs(script_id, 3).await.unwrap_or_default();

    let mut run_context = String::new();
    for r in recent_runs {
        run_context.push_str(&format!(
            "- Run #{} ({}, dry_run={}): status={}, error={:?}, logs={}\n",
            r.id,
            r.trigger_source,
            r.dry_run != 0,
            r.status,
            r.error_message,
            crate::format::truncate_chars(&r.logs_text, 240)
        ));
    }

    let user_msg = format!(
        "Existing script #{id} (v{ver}):\nName: {name}\nDescription: {desc}\nTrigger: {trig}\nCron: {cron:?}\nMatch regex: {regex:?}\nCapabilities: {caps}\n\nCurrent code:\n```js\n{code}\n```\n\nRecent run history:\n{runs}\n\nRevision instruction:\n{inst}",
        id = existing.id,
        ver = existing.version,
        name = existing.name,
        desc = existing.description,
        trig = existing.trigger_kind,
        cron = existing.cron_expr,
        regex = existing.match_regex,
        caps = existing.capabilities_json,
        code = existing.code,
        runs = if run_context.is_empty() { "None yet.".to_string() } else { run_context },
        inst = instruction
    );

    let (spec, repaired) =
        synthesize_with_repair(db, llm, "script_revise", Some(script_id), user_msg).await?;

    let caps_set = parse_capabilities(&spec.capabilities)?;
    let warnings = crate::sandbox::capabilities::capability_warnings(&caps_set);
    let canonical_caps: Vec<String> = caps_set.iter().map(|c| c.as_str().to_string()).collect();

    let combined_prompt = format!("{}\n\n[Revise]: {}", existing.prompt, instruction.trim());
    let script = db
        .revise_script(
            script_id,
            &ScriptUpdate {
                name: sanitize_name(&spec.name),
                description: spec.description.trim().to_string(),
                prompt: combined_prompt,
                code: spec.code,
                trigger_kind: spec.trigger_kind,
                cron_expr: spec.cron_expr,
                match_regex: spec.match_regex,
                capabilities: canonical_caps,
                max_writes_per_run: existing.max_writes_per_run,
            },
        )
        .await?;

    Ok(GenerateResult {
        script,
        warnings,
        repaired,
    })
}

async fn synthesize_with_repair(
    db: &Db,
    llm: &LlmClient,
    purpose: &str,
    script_id: Option<i64>,
    user_prompt: String,
) -> Result<(GeneratedSpec, bool)> {
    let mut messages = vec![ChatTurn {
        role: Role::User,
        content: user_prompt,
    }];

    for attempt in 0..2 {
        let req = LlmRequest {
            system_prompt: GENERATOR_SYSTEM_PROMPT.to_string(),
            messages: messages.clone(),
            temperature: 0.2,
            max_output_tokens: 4096,
            json_mode: true,
        };

        let started = Instant::now();
        let resp = match llm.complete(&req).await {
            Ok(r) => {
                let _ = db
                    .record_llm_usage(&NewLlmUsage {
                        purpose: purpose.to_string(),
                        script_id,
                        provider: llm.provider_name().to_string(),
                        model: llm.model_name().to_string(),
                        prompt_tokens: r.prompt_tokens as i64,
                        completion_tokens: r.completion_tokens as i64,
                        total_tokens: r.total_tokens as i64,
                        latency_ms: started.elapsed().as_millis() as i64,
                        status: "ok".to_string(),
                        error_code: None,
                    })
                    .await;
                r
            }
            Err(err) => {
                let _ = db
                    .record_llm_usage(&NewLlmUsage {
                        purpose: purpose.to_string(),
                        script_id,
                        provider: llm.provider_name().to_string(),
                        model: llm.model_name().to_string(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        total_tokens: 0,
                        latency_ms: started.elapsed().as_millis() as i64,
                        status: "error".to_string(),
                        error_code: Some(err.error_code().to_string()),
                    })
                    .await;
                return Err(anyhow!(err));
            }
        };

        match parse_and_validate_spec(&resp.text).await {
            Ok(spec) => return Ok((spec, attempt > 0)),
            Err(validation_err) => {
                if attempt == 1 {
                    return Err(validation_err
                        .context("Generated script failed validation after auto-repair"));
                }
                tracing::warn!(
                    error = %validation_err,
                    "Initial generated script failed validation; attempting LLM self-repair"
                );
                messages.push(ChatTurn {
                    role: Role::Assistant,
                    content: resp.text,
                });
                messages.push(ChatTurn {
                    role: Role::User,
                    content: format!(
                        "Your previous JSON/JS output failed validation with this exact error:\n{validation_err}\n\nReturn ONLY a corrected JSON object."
                    ),
                });
            }
        }
    }

    unreachable!()
}

pub async fn parse_and_validate_spec(raw: &str) -> Result<GeneratedSpec> {
    let cleaned = extract_json_object(raw);
    let mut spec: GeneratedSpec = serde_json::from_str(cleaned)
        .context("LLM did not return valid JSON matching spec schema")?;

    spec.trigger_kind = spec.trigger_kind.trim().to_lowercase();
    if !matches!(
        spec.trigger_kind.as_str(),
        "one_shot" | "on_message" | "cron" | "hybrid"
    ) {
        bail!("Invalid trigger_kind '{}'", spec.trigger_kind);
    }

    // Validate capabilities
    let _ = parse_capabilities(&spec.capabilities)?;

    // Validate cron if required or present
    if matches!(spec.trigger_kind.as_str(), "cron" | "hybrid") {
        let expr = spec
            .cron_expr
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("cron_expr is required when trigger_kind is '{}'", spec.trigger_kind))?;
        spec.cron_expr = Some(normalize_and_validate_cron(expr)?);
    } else if let Some(expr) = spec.cron_expr.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        spec.cron_expr = Some(normalize_and_validate_cron(expr)?);
    } else {
        spec.cron_expr = None;
    }

    // Validate optional match_regex
    if let Some(re) = spec.match_regex.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Regex::new(re).with_context(|| format!("Invalid match_regex '{re}'"))?;
        spec.match_regex = Some(re.to_string());
    } else {
        spec.match_regex = None;
    }

    // Syntax + entrypoint validation inside throwaway QuickJS runtime
    validate_script(&spec.code, &spec.trigger_kind).await?;

    Ok(spec)
}

fn extract_json_object(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(stripped) = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
    {
        if let Some(end) = stripped.rfind("```") {
            return stripped[..end].trim();
        }
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if start < end {
            return &trimmed[start..=end];
        }
    }
    trimmed
}

fn sanitize_name(raw: &str) -> String {
    let slug: String = raw
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "untitled-script".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn normalizes_five_and_six_field_cron() {
        assert_eq!(
            normalize_and_validate_cron("0 9 * * 1").unwrap(),
            "0 0 9 * * 1"
        );
        assert!(next_cron_occurrence("*/5 * * * *").is_ok());
        assert!(normalize_and_validate_cron("not a cron").is_err());
    }

    #[tokio::test]
    async fn auto_repairs_invalid_js_syntax_from_llm() {
        let server = MockServer::start().await;

        let bad_payload = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "name": "weekly-board",
                        "description": "Broken first draft",
                        "trigger_kind": "one_shot",
                        "capabilities": ["read_history"],
                        "code": "async function run(ctx) { if (true { }"
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70 }
        });

        let fixed_payload = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "name": "weekly-board",
                        "description": "Fixed weekly leaderboard",
                        "trigger_kind": "one_shot",
                        "capabilities": ["read_history", "send_message"],
                        "code": "async function run(ctx) { const msgs = await tg.getMessages({ limit: 10 }); log.info(msgs.length); }"
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 80, "completion_tokens": 35, "total_tokens": 115 }
        });

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(bad_payload))
            .up_to_n_times(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(fixed_payload))
            .mount(&server)
            .await;

        let db = Db::connect("sqlite::memory:").await.unwrap();
        let llm = LlmClient::new(
            "openai",
            "gpt-4o-mini".into(),
            "sk-test".into(),
            Some(server.uri()),
            false,
        )
        .unwrap();

        let generated = generate_new_script(&db, &llm, -100123, Some(42), "Make a leaderboard", 5)
            .await
            .unwrap();

        assert!(generated.repaired);
        assert_eq!(generated.script.status, "draft");
        assert_eq!(generated.script.name, "weekly-board");
        assert_eq!(generated.script.chat_id, -100123);
        assert_eq!(generated.script.thread_id, Some(42));
    }
}
