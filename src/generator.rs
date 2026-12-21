use crate::db::{
    BuildTraceRow, Db, FixProposalRow, NewBuildTrace, NewFixProposal, NewLlmUsage, NewProposal,
    NewScript, ProposalRow, ScriptRow, ScriptUpdate,
};
use crate::format::{escape_html, truncate_chars};
use crate::harness::{run_self_test_harness, HarnessReport};
use crate::llm::{ChatTurn, LlmClient, LlmRequest, Role};
use crate::sandbox::capabilities::parse_capabilities;
use crate::sandbox::db::SandboxDb;
use crate::sandbox::{
    execute_script, validate_script, EntryPoint, ExecutionResult, SandboxLimits,
};
use crate::tg::{TgGateway, TgMessage};
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use cron::Schedule;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

const PROPOSAL_SYSTEM_PROMPT: &str = r#"You are tgfucina, a careful Telegram automation architect.
Before writing ANY JavaScript code, you MUST first propose a clear, concise natural-language plan for the user to confirm, steer, or deny.

Reply with ONLY a valid JSON object matching this exact schema (no markdown fences, no commentary outside JSON):
{
  "reasoning": "Brief step-by-step chain-of-thought explaining your design choices and tradeoffs.",
  "title": "Short readable title (3-6 words)",
  "summary": "2-3 concise sentences explaining in plain language what the script will do.",
  "trigger_kind": "one_shot" | "on_message" | "cron" | "hybrid",
  "schedule_or_filter": "Human-readable schedule (e.g. 'Every Monday 09:00 UTC') or trigger filter (e.g. 'Messages starting with !score') or 'Manual run'",
  "reads": "What chat/topic messages it reads (or 'None')",
  "storage": "None, KV store, or isolated per-script SQLite DB (describe tables briefly)",
  "actions": "What stamped bot messages (prefixed with ⚒️ tgfucina) or emoji reactions it sends",
  "ai_cost": "None (pure deterministic JS) — or explain explicit runtime llm.complete() usage if genuinely required",
  "capabilities": ["read_history", "send_message", "react", "kv_storage", "db_storage", "llm_call"]
}

STRICT SAFETY, NON-RETROACTIVE & NON-IMPERSONATION RULES:
1. NON-RETROACTIVE BY DEFAULT: Scripts MUST operate ONLY on new messages arriving after activation (or future scheduled windows using `sinceUnix: ctx.activated_at_unix`), NEVER backfilling or scanning historical messages sent before activation — UNLESS the user explicitly asks to backfill/scan past history.
2. NEVER propose deleting messages — `delete_message` does NOT exist and is permanently forbidden.
3. NEVER propose editing the user's human messages or acting stealthily on the user's behalf. Every outgoing message is automatically stamped with `⚒️ tgfucina · <script>`. Reactions can use any valid Telegram emoji via `tg.react(msgId, emoji)` (defaulting to `🤖` if omitted).
4. Request ONLY the minimum capabilities needed. Prefer pure deterministic JS over `llm_call` unless AI summarization/classification is truly required.
5. Prefer `db_storage` (isolated per-sandbox SQLite DB) whenever the script tracks structured data, scores, history, or multi-field state; use `kv_storage` for tiny single-key values.
"#;

const GENERATOR_SYSTEM_PROMPT: &str = r#"You are tgfucina, an expert JavaScript engineer generating sandboxed Telegram MTProto userbot scripts for QuickJS (ES2020).

You MUST reply with ONLY a valid JSON object matching this exact schema (no markdown fences, no commentary outside JSON):
{
  "reasoning": "Step-by-step chain-of-thought explaining how you designed or repaired this code and edge cases handled.",
  "name": "short-kebab-slug",
  "description": "One concise sentence describing what this script does.",
  "trigger_kind": "one_shot" | "on_message" | "cron" | "hybrid",
  "cron_expr": "optional 5-field UTC cron like '0 9 * * 1' (required for cron/hybrid, null otherwise)",
  "match_regex": "optional regex pre-filter on message text for on_message/hybrid, or null",
  "capabilities": ["read_history", "send_message", "react", "kv_storage", "db_storage", "llm_call"],
  "code": "JavaScript source defining the required async entrypoint function(s)"
}

ENTRYPOINT RULES:
- trigger_kind = "one_shot": MUST define `async function run(ctx) { ... }`
- trigger_kind = "on_message": MUST define `async function onMessage(ctx) { ... }`
- trigger_kind = "cron": MUST define `async function onSchedule(ctx) { ... }`
- trigger_kind = "hybrid": MUST define BOTH `async function onMessage(ctx)` AND `async function onSchedule(ctx)`
- Do NOT use `export` or `import`; define top-level functions directly.

SANDBOX RUNTIME API (all host calls are async and already locked to the script's approved chat_id & thread_id):
- `ctx`: `{ script_id, script_name, chat_id, thread_id, dry_run, now_iso, now_unix, activated_at_unix, message? }`
  where `message` (present in `onMessage`) is:
  `{ id, chat_id, thread_id, sender_id, sender_name, sender_username, sender_is_bot, text, date_unix, outgoing, is_forwarded, reply_to_msg_id, reactions: [{ emoji, count }] }`
- `tg` (NEVER pass chat_id; scope is enforced by host; NO deleteMessage exists):
  - `await tg.getMessages({ limit?, offsetId?, minId?, sinceHours?, sinceUnix? })` -> array of message objects (requires `read_history`)
  - `await tg.getMessage(msgId)` -> single message object or null (requires `read_history`)
  - `await tg.searchMessages(query, limit?)` -> array of message objects (requires `read_history`)
  - `await tg.sendMessage(htmlText, { parseMode?: "html"|"plain", replyTo?: msgId, silent?: bool })` -> `{ messageId, simulated }` (requires `send_message`; host automatically stamps `⚒️ tgfucina · <script>` prefix)
  - `await tg.editMessage(msgId, htmlText, { parseMode?: "html"|"plain" })` -> `{ ok, simulated }` (requires `send_message`; ONLY allowed on messages previously sent by this script)
  - `await tg.react(msgId, emoji?)` -> `{ ok, emoji, simulated }` (requires `react`; accepts any Telegram reaction emoji such as `"🔥"`, `"🏆"`, `"👍"`, `"🤖"`, or `"custom:<document_id>"`; defaults to `"🤖"` if omitted)
- `db` (isolated per-script SQLite database; requires `db_storage`; do NOT use ATTACH/PRAGMA/VACUUM):
  - `await db.exec(sql, params?)` -> `{ changes, lastInsertRowid }`
  - `await db.query(sql, params?)` -> array of row objects (max 500 rows)
  - `await db.queryOne(sql, params?)` -> row object or null
- `kv` (namespaced to this script; requires `kv_storage`):
  - `await kv.get(key)` -> parsed JSON value or null
  - `await kv.set(key, value)` -> true
  - `await kv.delete(key)` -> boolean
  - `await kv.list(prefix?)` -> array of `{ key, value }`
  - `await kv.incr(key, delta?)` -> new number
- `llm` (ONLY include `llm_call` capability if the user explicitly needs AI summarization/classification/generation at runtime; calls are logged & budgeted):
  - `await llm.complete(prompt, { systemPrompt?, maxTokens?, temperature?, jsonMode? })` -> `{ text, tokens, simulated }`
- `log` / `console`: `log.info(...)`, `log.warn(...)`, `log.error(...)`
- `escapeHtml(str)`: escapes `&`, `<`, `>` for Telegram HTML (`<b>`, `<i>`, `<code>`, `<pre>`, `<blockquote expandable>`).

SAFETY & QUALITY RULES:
1. Principle of least privilege: request ONLY the minimum capabilities strictly needed.
2. NEVER request `delete_message` or call `tg.deleteMessage` (permanently forbidden).
3. NEVER request `llm_call` unless the task genuinely requires runtime LLM intelligence; prefer pure deterministic JS.
4. ALWAYS escape user-supplied names/text with `escapeHtml(...)` before embedding in HTML messages, and keep all HTML tags strictly balanced.
5. NON-RETROACTIVE BY DEFAULT: Do NOT backfill or scan historical messages sent before `ctx.activated_at_unix` unless the user explicitly asked for historical backfill. In `onMessage`, process only `ctx.message` and do not scan old history unless required.
6. In `onMessage`, remember that `tgfucina`'s own stamped messages AND all forwarded messages (`is_forwarded === true`) are ALREADY ignored by the host before `onMessage` runs, whereas messages sent directly by the owner have `ctx.message.outgoing === true`. Do NOT blindly skip `ctx.message.outgoing` when the owner also participates in the chat/game — only skip outgoing messages if explicitly requested. When scanning history with `tg.getMessages`, also skip `m.is_forwarded` messages.
7. Handle empty chat history, missing/empty `text`, null `sender_username`, and empty `reactions` arrays gracefully without throwing.
8. When using `db`, always use `CREATE TABLE IF NOT EXISTS ...` before querying so fresh/empty databases work cleanly.
"#;

const ERROR_DIAGNOSIS_SYSTEM_PROMPT: &str = r#"You are tgfucina's runtime error diagnostician and repair assistant.
A sandboxed QuickJS Telegram script exited with an error. Analyze the error, logs, and code, explain the root cause concisely in plain language, and propose a clean fix.

Reply with ONLY a valid JSON object matching this exact schema (no markdown fences, no commentary outside JSON):
{
  "reasoning": "Step-by-step chain-of-thought tracing the error and how your patch resolves it.",
  "diagnosis": "1-2 concise sentences explaining why the script failed.",
  "fix_summary": "1 concise sentence describing what the proposed fix changes.",
  "capabilities": ["read_history", "send_message", "react", "kv_storage", "db_storage", "llm_call"],
  "code": "Full corrected JavaScript source code"
}

RULES:
- NEVER add `delete_message` (permanently forbidden).
- Keep capabilities minimal; only add a capability if strictly needed to fix a PermissionDenied error.
- Always preserve the script's required entrypoint (`run`, `onMessage`, `onSchedule`, or both for `hybrid`).
- Always escape user-supplied strings with `escapeHtml(...)` and guard null/undefined fields and empty arrays.
"#;

const SELF_CHECK_SYSTEM_PROMPT: &str = r#"You are tgfucina's script self-checker and verifier.
The user invoked `.check` while replying to a specific Telegram message to verify whether a script behaved as intended on that message.

You are given:
- The script's requirements/prompt, metadata (`trigger_kind`, `match_regex`, `capabilities`), and full JavaScript code.
- The exact Telegram message the user replied to (`id`, `sender_name`, `outgoing`, `sender_is_bot`, `text`, `reply_to_msg_id`, `reactions`).
- Whether `match_regex` matched.
- The exact isolated dry-run replay result (errors, logs, simulated Telegram/DB/KV actions) AND a snapshot of the script's live SandboxDB & recent runs.
- An optional note from the user describing what they expected.

Reply with ONLY a valid JSON object matching this exact schema (no markdown fences, no commentary outside JSON):
{
  "reasoning": "Step-by-step CoT tracing the message through match_regex, code branches (including outgoing/bot checks, regex captures, SQL queries), and comparing expected vs actual behavior.",
  "verdict": "pass" | "mismatch" | "error",
  "expected": "1-2 concise sentences describing what the script SHOULD have done on this message.",
  "actual": "1-2 concise sentences describing what the script ACTUALLY did on this message (and why).",
  "needs_fix": true | false,
  "diagnosis": "Concise root cause if verdict is mismatch or error, or empty string if pass.",
  "fix_summary": "1 concise sentence summarizing the fix if needs_fix is true, else empty string.",
  "capabilities": ["read_history", "send_message", "react", "kv_storage", "db_storage", "llm_call"],
  "code": "Full corrected JavaScript source code if needs_fix is true, else empty string"
}

RULES:
- Be ruthlessly honest: if the script skipped a valid message (e.g. because `msg.outgoing` was true, or a regex didn't match `#123` vs `123`, or emoji parsing missed an icon), set `verdict: "mismatch"`, `needs_fix: true`, and provide a clean corrected `code`.
- Note: a proposed fix updates `code` and `capabilities`. If `match_regex` itself blocked the message, clearly state that in `diagnosis` so the user knows to also run `.revise` if `match_regex` needs changing.
- NEVER add `delete_message` (permanently forbidden).
- Preserve the script's required entrypoint (`onMessage`, `run`, `onSchedule`, or both for `hybrid`).
"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfCheckSpec {
    #[serde(default)]
    pub reasoning: Option<String>,
    pub verdict: String,
    pub expected: String,
    pub actual: String,
    #[serde(default)]
    pub needs_fix: bool,
    #[serde(default)]
    pub diagnosis: String,
    #[serde(default)]
    pub fix_summary: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub code: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SelfCheckResult {
    pub script: ScriptRow,
    pub target_msg_id: i32,
    pub regex_matched: Option<bool>,
    pub replay: ExecutionResult,
    pub verdict: String,
    pub expected: String,
    pub actual: String,
    pub diagnosis: String,
    pub reasoning: String,
    pub fix_proposal: Option<FixProposalRow>,
    pub trace_id: Option<i64>,
}

const ASK_SYSTEM_PROMPT: &str = r#"You are tgfucina's read-only assistant answering the user's questions about their Telegram scripts — such as where/when a script is able to run, what it does, its capabilities, its SQLite/KV data, why it did or didn't trigger, or how it interacts with messages.

Reply with ONLY a valid JSON object matching this exact schema (no markdown fences, no commentary outside JSON):
{
  "reasoning": "Brief step-by-step analysis checking the script metadata, scope lock, status, triggers, capabilities, code, and host rules.",
  "answer": "Clear, concise, accurate natural-language reply in the SAME language the user asked in. Plain text only (no raw HTML tags; short bullet points or inline backticks are fine)."
}

HOST RUNTIME RULES (enforced in Rust — scripts cannot bypass these):
1. Scope lock: Every script is strictly locked to its configured `chat_id` and `thread_id`.
   - If `thread_id > 0`: the script can ONLY trigger on and access that specific Forum Topic inside that chat.
   - If `thread_id == 0`: locked to the General topic / non-forum chat of that `chat_id`.
   - If `thread_id` is null: can run across all topics of that single `chat_id`, and NEVER in any other chat.
2. Status: Only scripts with `status = "active"` run automatically on live messages or cron schedules. Scripts in `draft`, `paused`, or `errored` do NOT run live until activated with `.approve <id>`.
3. Forwarded messages: The host runtime ignores ALL forwarded messages (`is_forwarded = true`) — neither commands nor `onMessage` scripts ever trigger on them.
4. Non-retroactive by default: Scripts act only on new messages arriving after activation (`ctx.activated_at_unix`) unless explicitly written to backfill.
5. Safety & branding: `delete_message` does not exist; outgoing bot messages are always stamped `⚒️ tgfucina`; `tg.editMessage` only edits messages previously sent by `tgfucina`; `tg.react(msgId, emoji)` supports any Telegram reaction emoji (defaulting to 🤖).
6. Read-only mode: You are answering a question only — never claim you modified, approved, paused, or ran any script. If a change is needed, briefly mention the relevant command (e.g. `.approve <id>`, `.revise <id> <changes>`, `.check <id>`).
7. Ground every detail strictly in the provided script metadata, code, DB state, and runs. Never invent behavior not present in the code."#;

#[derive(Debug, Clone, Deserialize)]
struct AskSpec {
    #[serde(default)]
    reasoning: Option<String>,
    answer: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AskResult {
    pub question: String,
    pub focused_script_ids: Vec<i64>,
    pub answer: String,
    pub reasoning: String,
    pub trace_id: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NaturalProposalSpec {
    #[serde(default)]
    pub reasoning: Option<String>,
    pub title: String,
    pub summary: String,
    pub trigger_kind: String,
    #[serde(default)]
    pub schedule_or_filter: String,
    #[serde(default)]
    pub reads: String,
    #[serde(default)]
    pub storage: String,
    #[serde(default)]
    pub actions: String,
    #[serde(default)]
    pub ai_cost: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedSpec {
    #[serde(default)]
    pub reasoning: Option<String>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosedFixSpec {
    #[serde(default)]
    pub reasoning: Option<String>,
    pub diagnosis: String,
    pub fix_summary: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    pub code: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateResult {
    pub script: ScriptRow,
    pub warnings: Vec<String>,
    pub repaired: bool,
    pub harness: HarnessReport,
    pub traces: Vec<BuildTraceRow>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProposalResult {
    pub proposal: ProposalRow,
    pub spec: NaturalProposalSpec,
    pub warnings: Vec<String>,
    pub traces: Vec<BuildTraceRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PromptTurnRecord {
    role: String,
    text: String,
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

// ── Phase 1: Natural-Language Proposal & Steering ────────────────────────

pub async fn create_script_proposal(
    db: &Db,
    llm: &LlmClient,
    chat_id: i64,
    thread_id: Option<i64>,
    prompt: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<ProposalResult> {
    let scope_desc = format_scope_context(db, chat_id, thread_id).await?;
    let reply_block = format_reply_context(replied_msg);
    let user_msg = format!(
        "{scope_desc}{reply_block}\n\nUser request:\n{}",
        prompt.trim()
    );

    let (spec, trace_ids) = call_proposal_llm(
        db,
        llm,
        "script_proposal",
        None,
        "proposal",
        None,
        vec![ChatTurn {
            role: Role::User,
            content: user_msg,
        }],
    )
    .await?;

    let caps_set = parse_capabilities(&spec.capabilities)?;
    let warnings = crate::sandbox::capabilities::capability_warnings(&caps_set);
    let md = format_proposal_markdown(&spec);
    let history = serde_json::to_string(&vec![
        PromptTurnRecord {
            role: "user".into(),
            text: prompt.trim().to_string(),
        },
        PromptTurnRecord {
            role: "assistant".into(),
            text: serde_json::to_string(&spec).unwrap_or_default(),
        },
    ])?;

    let reply_ctx_json = replied_msg.and_then(|m| serde_json::to_string(m).ok());
    let proposal = db
        .create_proposal(&NewProposal {
            chat_id,
            thread_id,
            reply_to_msg_id: replied_msg.map(|m| m.id as i64),
            reply_context_json: reply_ctx_json,
            prompt_history_json: history,
            proposal_markdown: md,
            proposed_spec_json: Some(serde_json::to_string(&spec)?),
        })
        .await?;

    let _ = db
        .attach_traces_to_entity(&trace_ids, "proposal", proposal.id)
        .await;
    let traces = db
        .list_build_traces(Some("proposal"), Some(proposal.id), 20)
        .await
        .unwrap_or_default();

    Ok(ProposalResult {
        proposal,
        spec,
        warnings,
        traces,
    })
}

pub async fn steer_script_proposal(
    db: &Db,
    llm: &LlmClient,
    proposal_id: i64,
    steering_note: &str,
    extra_replied_msg: Option<&TgMessage>,
) -> Result<ProposalResult> {
    let existing = db
        .get_proposal(proposal_id)
        .await?
        .with_context(|| format!("Proposal #{proposal_id} not found"))?;
    if !matches!(existing.status.as_str(), "pending" | "steering") {
        bail!(
            "Proposal #{proposal_id} is '{}' and can no longer be steered",
            existing.status
        );
    }

    let scope_desc = format_scope_context(db, existing.chat_id, existing.thread_id).await?;
    let stored_reply: Option<TgMessage> = existing
        .reply_context_json
        .as_deref()
        .and_then(|j| serde_json::from_str(j).ok());
    let reply_block = format_reply_context(extra_replied_msg.or(stored_reply.as_ref()));

    let mut history: Vec<PromptTurnRecord> =
        serde_json::from_str(&existing.prompt_history_json).unwrap_or_default();

    let mut turns = Vec::new();
    for (i, item) in history.iter().enumerate() {
        let content = if i == 0 && item.role == "user" {
            format!("{scope_desc}{reply_block}\n\nUser request:\n{}", item.text)
        } else {
            item.text.clone()
        };
        turns.push(ChatTurn {
            role: if item.role == "assistant" {
                Role::Assistant
            } else {
                Role::User
            },
            content,
        });
    }

    let steer_msg = format!(
        "Please update the natural-language proposal according to this user feedback:\n{}",
        steering_note.trim()
    );
    turns.push(ChatTurn {
        role: Role::User,
        content: steer_msg,
    });

    let (spec, _trace_ids) = call_proposal_llm(
        db,
        llm,
        "script_proposal_steer",
        None,
        "proposal",
        Some(proposal_id),
        turns,
    )
    .await?;
    let caps_set = parse_capabilities(&spec.capabilities)?;
    let warnings = crate::sandbox::capabilities::capability_warnings(&caps_set);
    let md = format_proposal_markdown(&spec);

    history.push(PromptTurnRecord {
        role: "user".into(),
        text: steering_note.trim().to_string(),
    });
    history.push(PromptTurnRecord {
        role: "assistant".into(),
        text: serde_json::to_string(&spec).unwrap_or_default(),
    });

    let updated = db
        .update_proposal_content(
            proposal_id,
            &serde_json::to_string(&history)?,
            &md,
            Some(&serde_json::to_string(&spec)?),
        )
        .await?;

    let traces = db
        .list_build_traces(Some("proposal"), Some(proposal_id), 20)
        .await
        .unwrap_or_default();

    Ok(ProposalResult {
        proposal: updated,
        spec,
        warnings,
        traces,
    })
}

async fn call_proposal_llm(
    db: &Db,
    llm: &LlmClient,
    purpose: &str,
    script_id: Option<i64>,
    entity_kind: &str,
    entity_id: Option<i64>,
    mut messages: Vec<ChatTurn>,
) -> Result<(NaturalProposalSpec, Vec<i64>)> {
    let mut trace_ids = Vec::new();
    for attempt in 0..2 {
        let req = LlmRequest {
            system_prompt: PROPOSAL_SYSTEM_PROMPT.to_string(),
            messages: messages.clone(),
            temperature: 0.3,
            max_output_tokens: 4096,
            json_mode: true,
        };
        let started = Instant::now();
        let resp = complete_and_record_llm(db, llm, purpose, script_id, &req).await?;
        let duration_ms = started.elapsed().as_millis() as i64;
        let cleaned = extract_json_object(&resp.text);
        match serde_json::from_str::<NaturalProposalSpec>(cleaned) {
            Ok(mut spec) => {
                spec.trigger_kind = spec.trigger_kind.trim().to_lowercase();
                if !matches!(
                    spec.trigger_kind.as_str(),
                    "one_shot" | "on_message" | "cron" | "hybrid"
                ) {
                    spec.trigger_kind = "one_shot".into();
                }
                let cot = combine_cot(resp.reasoning.as_deref(), spec.reasoning.as_deref());
                if let Err(cap_err) = parse_capabilities(&spec.capabilities) {
                    if let Ok(tid) = db
                        .record_build_trace(&NewBuildTrace {
                            entity_kind: entity_kind.into(),
                            entity_id,
                            stage: format!("{purpose}_attempt_{}", attempt + 1),
                            status: "error".into(),
                            provider: Some(llm.provider_name().into()),
                            model: Some(llm.model_name().into()),
                            duration_ms,
                            tokens: resp.total_tokens as i64,
                            reasoning_text: cot,
                            log_text: format!("Capability validation failed: {cap_err}"),
                        })
                        .await
                    {
                        trace_ids.push(tid);
                    }
                    if attempt == 1 {
                        return Err(cap_err);
                    }
                    messages.push(ChatTurn {
                        role: Role::Assistant,
                        content: resp.text,
                    });
                    messages.push(ChatTurn {
                        role: Role::User,
                        content: format!(
                            "Invalid capabilities in proposal: {cap_err}. Return ONLY corrected JSON."
                        ),
                    });
                    continue;
                }
                if let Ok(tid) = db
                    .record_build_trace(&NewBuildTrace {
                        entity_kind: entity_kind.into(),
                        entity_id,
                        stage: format!("{purpose}_attempt_{}", attempt + 1),
                        status: "ok".into(),
                        provider: Some(llm.provider_name().into()),
                        model: Some(llm.model_name().into()),
                        duration_ms,
                        tokens: resp.total_tokens as i64,
                        reasoning_text: cot,
                        log_text: format!(
                            "Proposed '{}' (trigger={}, caps={:?})",
                            spec.title, spec.trigger_kind, spec.capabilities
                        ),
                    })
                    .await
                {
                    trace_ids.push(tid);
                }
                return Ok((spec, trace_ids));
            }
            Err(err) => {
                if let Ok(tid) = db
                    .record_build_trace(&NewBuildTrace {
                        entity_kind: entity_kind.into(),
                        entity_id,
                        stage: format!("{purpose}_attempt_{}", attempt + 1),
                        status: "error".into(),
                        provider: Some(llm.provider_name().into()),
                        model: Some(llm.model_name().into()),
                        duration_ms,
                        tokens: resp.total_tokens as i64,
                        reasoning_text: resp.reasoning.clone().unwrap_or_default(),
                        log_text: format!("Proposal JSON parse failed: {err}"),
                    })
                    .await
                {
                    trace_ids.push(tid);
                }
                if attempt == 1 {
                    return Err(anyhow!("LLM returned invalid proposal JSON: {err}"));
                }
                messages.push(ChatTurn {
                    role: Role::Assistant,
                    content: resp.text,
                });
                messages.push(ChatTurn {
                    role: Role::User,
                    content: format!(
                        "Your proposal was not valid JSON ({err}). Return ONLY a valid JSON object matching the schema."
                    ),
                });
            }
        }
    }
    unreachable!()
}

pub fn format_proposal_markdown(spec: &NaturalProposalSpec) -> String {
    let caps = if spec.capabilities.is_empty() {
        "none".to_string()
    } else {
        spec.capabilities.join(", ")
    };
    format!(
        "<b>{}</b>\n{}\n• <b>Trigger:</b> <code>{}</code> ({})\n• <b>Reads:</b> {}\n• <b>Storage:</b> {}\n• <b>Actions:</b> {}\n• <b>AI cost:</b> {}\n• <b>Caps:</b> <code>{}</code>",
        escape_html(&spec.title),
        escape_html(&spec.summary),
        escape_html(&spec.trigger_kind),
        escape_html(&spec.schedule_or_filter),
        escape_html(&spec.reads),
        escape_html(&spec.storage),
        escape_html(&spec.actions),
        escape_html(&spec.ai_cost),
        escape_html(&caps),
    )
}

// ── Phase 2: Implement Proposal / Generate / Revise with Self-Testing Harness ─

#[allow(clippy::too_many_arguments)]
pub async fn implement_proposal(
    db: &Db,
    llm: &LlmClient,
    live_tg: Option<Arc<dyn TgGateway>>,
    proposal_id: i64,
    default_max_writes: usize,
    limits: &SandboxLimits,
    max_attempts: usize,
) -> Result<GenerateResult> {
    let proposal = db
        .get_proposal(proposal_id)
        .await?
        .with_context(|| format!("Proposal #{proposal_id} not found"))?;
    if !matches!(proposal.status.as_str(), "pending" | "steering") {
        bail!(
            "Proposal #{proposal_id} is '{}' and cannot be implemented",
            proposal.status
        );
    }

    let _ = db.set_proposal_status(proposal_id, "building").await;

    let scope_desc = format_scope_context(db, proposal.chat_id, proposal.thread_id).await?;
    let replied_msg: Option<TgMessage> = proposal
        .reply_context_json
        .as_deref()
        .and_then(|j| serde_json::from_str(j).ok());
    let reply_block = format_reply_context(replied_msg.as_ref());

    let history: Vec<PromptTurnRecord> =
        serde_json::from_str(&proposal.prompt_history_json).unwrap_or_default();
    let user_prompts: Vec<String> = history
        .iter()
        .filter(|h| h.role == "user")
        .map(|h| h.text.clone())
        .collect();
    let combined_prompt = user_prompts.join("\n[Steer]: ");
    let confirmed_spec_json = proposal.proposed_spec_json.as_deref().unwrap_or("{}");

    let user_msg = format!(
        "{scope_desc}{reply_block}\n\nConfirmed Natural-Language Proposal:\n{confirmed_spec_json}\n\nUser Requirements & Steering:\n{combined_prompt}\n\nNow implement this exact confirmed proposal in JavaScript."
    );

    let res = synthesize_and_verify_with_harness(
        db,
        llm,
        live_tg,
        "script_generate",
        "proposal",
        Some(proposal_id),
        None,
        proposal.chat_id,
        proposal.thread_id,
        default_max_writes,
        user_msg,
        limits,
        max_attempts,
    )
    .await;

    let (spec, harness, trace_ids) = match res {
        Ok(ok) => ok,
        Err(err) => {
            let _ = db.set_proposal_status(proposal_id, "pending").await;
            return Err(err);
        }
    };

    let caps_set = parse_capabilities(&spec.capabilities)?;
    let warnings = crate::sandbox::capabilities::capability_warnings(&caps_set);
    let canonical_caps: Vec<String> = caps_set.iter().map(|c| c.as_str().to_string()).collect();

    let script = db
        .create_script(&NewScript {
            name: sanitize_name(&spec.name),
            description: spec.description.trim().to_string(),
            prompt: combined_prompt,
            code: spec.code,
            chat_id: proposal.chat_id,
            thread_id: proposal.thread_id,
            trigger_kind: spec.trigger_kind,
            cron_expr: spec.cron_expr,
            match_regex: spec.match_regex,
            capabilities: canonical_caps,
            max_writes_per_run: default_max_writes as i64,
        })
        .await?;

    let report_json = serde_json::to_string(&harness).ok();
    let _ = db
        .update_latest_revision_report(
            script.id,
            script.version,
            &format!("Implemented from Proposal #{proposal_id}"),
            "proposal",
            report_json.as_deref(),
        )
        .await;
    let _ = db.mark_proposal_implemented(proposal_id, script.id).await;
    let _ = db
        .attach_traces_to_entity(&trace_ids, "script", script.id)
        .await;
    let traces = db
        .list_build_traces(Some("script"), Some(script.id), 30)
        .await
        .unwrap_or_default();

    Ok(GenerateResult {
        script,
        warnings,
        repaired: harness.repaired,
        harness,
        traces,
    })
}

#[allow(clippy::too_many_arguments)]
pub async fn generate_new_script(
    db: &Db,
    llm: &LlmClient,
    live_tg: Option<Arc<dyn TgGateway>>,
    chat_id: i64,
    thread_id: Option<i64>,
    prompt: &str,
    default_max_writes: usize,
    limits: &SandboxLimits,
    max_attempts: usize,
) -> Result<GenerateResult> {
    let scope_desc = format_scope_context(db, chat_id, thread_id).await?;
    let user_msg = format!("{scope_desc}\n\nUser instruction:\n{prompt}");

    let (spec, harness, trace_ids) = synthesize_and_verify_with_harness(
        db,
        llm,
        live_tg,
        "script_generate",
        "script",
        None,
        None,
        chat_id,
        thread_id,
        default_max_writes,
        user_msg,
        limits,
        max_attempts,
    )
    .await?;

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

    let report_json = serde_json::to_string(&harness).ok();
    let _ = db
        .update_latest_revision_report(
            script.id,
            script.version,
            "Direct generation (verified by self-test harness)",
            "initial",
            report_json.as_deref(),
        )
        .await;
    let _ = db
        .attach_traces_to_entity(&trace_ids, "script", script.id)
        .await;
    let traces = db
        .list_build_traces(Some("script"), Some(script.id), 30)
        .await
        .unwrap_or_default();

    Ok(GenerateResult {
        script,
        warnings,
        repaired: harness.repaired,
        harness,
        traces,
    })
}

#[allow(clippy::too_many_arguments)]
pub async fn revise_existing_script(
    db: &Db,
    llm: &LlmClient,
    live_tg: Option<Arc<dyn TgGateway>>,
    script_id: i64,
    instruction: &str,
    replied_msg: Option<&TgMessage>,
    limits: &SandboxLimits,
    max_attempts: usize,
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
            truncate_chars(&r.logs_text, 240)
        ));
    }

    let reply_block = format_reply_context(replied_msg);
    let user_msg = format!(
        "Existing script #{id} (v{ver}):\nName: {name}\nDescription: {desc}\nTrigger: {trig}\nCron: {cron:?}\nMatch regex: {regex:?}\nCapabilities: {caps}\n\nCurrent code:\n```js\n{code}\n```\n\nRecent run history:\n{runs}{reply_block}\n\nRevision instruction:\n{inst}",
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

    let (spec, harness, _trace_ids) = synthesize_and_verify_with_harness(
        db,
        llm,
        live_tg,
        "script_revise",
        "script",
        Some(script_id),
        Some(script_id),
        existing.chat_id,
        existing.thread_id,
        existing.max_writes_per_run.max(1) as usize,
        user_msg,
        limits,
        max_attempts,
    )
    .await?;

    let caps_set = parse_capabilities(&spec.capabilities)?;
    let warnings = crate::sandbox::capabilities::capability_warnings(&caps_set);
    let canonical_caps: Vec<String> = caps_set.iter().map(|c| c.as_str().to_string()).collect();

    let combined_prompt = format!("{}\n\n[Revise]: {}", existing.prompt, instruction.trim());
    let report_json = serde_json::to_string(&harness).ok();
    let script = db
        .revise_script_with_meta(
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
            &format!("Revision: {}", truncate_chars(instruction.trim(), 120)),
            "revise",
            report_json.as_deref(),
            false,
        )
        .await?;

    let traces = db
        .list_build_traces(Some("script"), Some(script_id), 30)
        .await
        .unwrap_or_default();

    Ok(GenerateResult {
        script,
        warnings,
        repaired: harness.repaired,
        harness,
        traces,
    })
}

/// Core self-coding, self-testing, and self-correcting harness loop:
/// Generates JS -> validates schema/syntax -> executes synthetic empty & fixture tests
/// and read-only dry-run -> automatically feeds any failure back to the LLM to self-correct.
///
/// Persists live LLM CoT and detailed harness logs to `build_traces` at every step.
#[allow(clippy::too_many_arguments)]
async fn synthesize_and_verify_with_harness(
    db: &Db,
    llm: &LlmClient,
    live_tg: Option<Arc<dyn TgGateway>>,
    purpose: &str,
    entity_kind: &str,
    entity_id: Option<i64>,
    script_id: Option<i64>,
    chat_id: i64,
    thread_id: Option<i64>,
    max_writes: usize,
    user_prompt: String,
    limits: &SandboxLimits,
    max_attempts: usize,
) -> Result<(GeneratedSpec, HarnessReport, Vec<i64>)> {
    let attempts_cap = max_attempts.clamp(1, 6);
    let mut messages = vec![ChatTurn {
        role: Role::User,
        content: user_prompt,
    }];
    let mut trace_ids = Vec::new();

    for attempt in 1..=attempts_cap {
        let req = LlmRequest {
            system_prompt: GENERATOR_SYSTEM_PROMPT.to_string(),
            messages: messages.clone(),
            temperature: 0.2,
            max_output_tokens: 8192,
            json_mode: true,
        };

        let synth_stage = if attempt == 1 {
            format!("synthesize_attempt_{attempt}")
        } else {
            format!("self_repair_attempt_{attempt}")
        };
        let llm_started = Instant::now();
        let resp = complete_and_record_llm(db, llm, purpose, script_id, &req).await?;
        let llm_ms = llm_started.elapsed().as_millis() as i64;

        let spec = match parse_and_validate_spec(&resp.text).await {
            Ok(s) => {
                let cot = combine_cot(resp.reasoning.as_deref(), s.reasoning.as_deref());
                tracing::info!(
                    stage = %synth_stage,
                    script_name = %s.name,
                    tokens = resp.total_tokens,
                    cot_chars = cot.len(),
                    "Synthesized candidate script"
                );
                if let Ok(tid) = db
                    .record_build_trace(&NewBuildTrace {
                        entity_kind: entity_kind.into(),
                        entity_id,
                        stage: synth_stage,
                        status: "ok".into(),
                        provider: Some(llm.provider_name().into()),
                        model: Some(llm.model_name().into()),
                        duration_ms: llm_ms,
                        tokens: resp.total_tokens as i64,
                        reasoning_text: cot,
                        log_text: format!(
                            "Generated '{}' (trigger={}, caps={:?}, {} lines of JS) — static check OK",
                            s.name,
                            s.trigger_kind,
                            s.capabilities,
                            s.code.lines().count()
                        ),
                    })
                    .await
                {
                    trace_ids.push(tid);
                }
                s
            }
            Err(validation_err) => {
                if let Ok(tid) = db
                    .record_build_trace(&NewBuildTrace {
                        entity_kind: entity_kind.into(),
                        entity_id,
                        stage: synth_stage,
                        status: "error".into(),
                        provider: Some(llm.provider_name().into()),
                        model: Some(llm.model_name().into()),
                        duration_ms: llm_ms,
                        tokens: resp.total_tokens as i64,
                        reasoning_text: resp.reasoning.clone().unwrap_or_default(),
                        log_text: format!("Static validation failed:\n{validation_err}"),
                    })
                    .await
                {
                    trace_ids.push(tid);
                }
                if attempt == attempts_cap {
                    return Err(validation_err
                        .context("Generated script failed static validation after self-repair"));
                }
                tracing::warn!(
                    attempt,
                    error = %validation_err,
                    "Generated script failed static validation; triggering LLM self-repair"
                );
                messages.push(ChatTurn {
                    role: Role::Assistant,
                    content: resp.text,
                });
                messages.push(ChatTurn {
                    role: Role::User,
                    content: format!(
                        "Your previous JSON/JS output failed static validation:\n{validation_err}\n\nFix the issue and return ONLY a corrected JSON object."
                    ),
                });
                continue;
            }
        };

        // Build candidate ScriptRow to run inside the automated self-test harness
        let now = Utc::now().to_rfc3339();
        let candidate = ScriptRow {
            id: script_id.unwrap_or(0),
            name: sanitize_name(&spec.name),
            description: spec.description.clone(),
            prompt: String::new(),
            code: spec.code.clone(),
            version: 1,
            status: "draft".into(),
            chat_id,
            thread_id,
            trigger_kind: spec.trigger_kind.clone(),
            cron_expr: spec.cron_expr.clone(),
            match_regex: spec.match_regex.clone(),
            capabilities_json: serde_json::to_string(&spec.capabilities)
                .unwrap_or_else(|_| "[]".into()),
            max_writes_per_run: max_writes as i64,
            consecutive_errors: 0,
            last_run_at: None,
            next_run_at: None,
            created_at: now.clone(),
            updated_at: now,
        };

        let harness_started = Instant::now();
        let mut report =
            run_self_test_harness(&candidate, live_tg.clone(), db, llm, limits).await;
        report.attempts = attempt;
        report.repaired = attempt > 1;
        let harness_ms = harness_started.elapsed().as_millis() as i64;

        let harness_log = format_harness_trace_log(&report);
        if let Ok(tid) = db
            .record_build_trace(&NewBuildTrace {
                entity_kind: entity_kind.into(),
                entity_id,
                stage: format!("harness_attempt_{attempt}"),
                status: if report.passed { "ok" } else { "error" }.into(),
                provider: None,
                model: None,
                duration_ms: harness_ms,
                tokens: 0,
                reasoning_text: String::new(),
                log_text: harness_log,
            })
            .await
        {
            trace_ids.push(tid);
        }

        if report.passed {
            return Ok((spec, report, trace_ids));
        }

        let failure_details = report.failure_feedback();
        if attempt == attempts_cap {
            tracing::warn!(
                attempt,
                failures = %failure_details,
                "Self-test harness exhausted max attempts; returning draft with failure report"
            );
            return Ok((spec, report, trace_ids));
        }

        tracing::warn!(
            attempt,
            failures = %failure_details,
            "Self-test harness detected runtime/HTML failure; triggering automatic LLM self-correction"
        );
        messages.push(ChatTurn {
            role: Role::Assistant,
            content: resp.text,
        });
        messages.push(ChatTurn {
            role: Role::User,
            content: format!(
                "Your script compiled, but FAILED automated sandbox testing:\n{failure_details}\nFix the root cause (check null/empty guards, capability declarations, SQL schema creation with IF NOT EXISTS, and escapeHtml() on user text) and return ONLY the corrected JSON object."
            ),
        });
    }

    unreachable!()
}

// ── Phase 3: Runtime Error Diagnosis & User-Approved Versioned Fixes ─────

pub async fn diagnose_error_and_propose_fix(
    db: &Db,
    llm: &LlmClient,
    script: &ScriptRow,
    run_id: Option<i64>,
    trigger_source: &str,
    error_text: &str,
    logs_text: &str,
) -> Result<FixProposalRow> {
    let user_prompt = format!(
        "Script #{id} '{name}' (v{ver}, trigger={trig}, caps={caps}) failed during '{src}'.\n\nError:\n{err}\n\nCaptured logs:\n{logs}\n\nCurrent code:\n```js\n{code}\n```\n\nDiagnose why this happened and propose a clean, minimal fix.",
        id = script.id,
        name = script.name,
        ver = script.version,
        trig = script.trigger_kind,
        caps = script.capabilities_json,
        src = trigger_source,
        err = truncate_chars(error_text, 1200),
        logs = if logs_text.trim().is_empty() {
            "(no logs)".to_string()
        } else {
            truncate_chars(logs_text, 800)
        },
        code = script.code,
    );

    let (spec, trace_ids) = call_fix_diagnosis_llm(
        db,
        llm,
        "error_diagnose",
        Some(script.id),
        "fix",
        None,
        &script.trigger_kind,
        vec![ChatTurn {
            role: Role::User,
            content: user_prompt.clone(),
        }],
    )
    .await?;

    let caps_set = parse_capabilities(&spec.capabilities)?;
    let canonical_caps: Vec<String> = caps_set.iter().map(|c| c.as_str().to_string()).collect();

    let history = serde_json::to_string(&vec![
        PromptTurnRecord {
            role: "user".into(),
            text: user_prompt,
        },
        PromptTurnRecord {
            role: "assistant".into(),
            text: serde_json::to_string(&spec).unwrap_or_default(),
        },
    ])?;

    let row = db
        .create_fix_proposal(&NewFixProposal {
            script_id: script.id,
            run_id,
            from_version: script.version,
            chat_id: script.chat_id,
            thread_id: script.thread_id,
            error_summary: truncate_chars(error_text, 400),
            diagnosis_text: spec.diagnosis.trim().to_string(),
            fix_summary: spec.fix_summary.trim().to_string(),
            proposed_code: spec.code,
            proposed_capabilities: canonical_caps,
            steering_history_json: history,
        })
        .await?;

    let _ = db.attach_traces_to_entity(&trace_ids, "fix", row.id).await;
    Ok(row)
}

pub async fn steer_fix_proposal(
    db: &Db,
    llm: &LlmClient,
    fix_id: i64,
    steering_note: &str,
) -> Result<FixProposalRow> {
    let fix = db
        .get_fix_proposal(fix_id)
        .await?
        .with_context(|| format!("Fix proposal #{fix_id} not found"))?;
    if fix.status != "pending" {
        bail!("Fix proposal #{fix_id} is '{}' and cannot be steered", fix.status);
    }
    let script = db
        .get_script(fix.script_id)
        .await?
        .with_context(|| format!("Script #{} not found", fix.script_id))?;

    let mut history: Vec<PromptTurnRecord> =
        serde_json::from_str(&fix.steering_history_json).unwrap_or_default();
    let mut turns: Vec<ChatTurn> = history
        .iter()
        .map(|h| ChatTurn {
            role: if h.role == "assistant" {
                Role::Assistant
            } else {
                Role::User
            },
            content: h.text.clone(),
        })
        .collect();
    turns.push(ChatTurn {
        role: Role::User,
        content: format!(
            "Adjust the proposed fix based on user feedback:\n{}",
            steering_note.trim()
        ),
    });

    let (spec, _trace_ids) = call_fix_diagnosis_llm(
        db,
        llm,
        "error_diagnose_steer",
        Some(script.id),
        "fix",
        Some(fix_id),
        &script.trigger_kind,
        turns,
    )
    .await?;

    let caps_set = parse_capabilities(&spec.capabilities)?;
    let canonical_caps: Vec<String> = caps_set.iter().map(|c| c.as_str().to_string()).collect();

    history.push(PromptTurnRecord {
        role: "user".into(),
        text: steering_note.trim().to_string(),
    });
    history.push(PromptTurnRecord {
        role: "assistant".into(),
        text: serde_json::to_string(&spec).unwrap_or_default(),
    });

    db.update_fix_proposal(
        fix_id,
        spec.diagnosis.trim(),
        spec.fix_summary.trim(),
        &spec.code,
        &canonical_caps,
        &serde_json::to_string(&history)?,
    )
    .await
}

/// Applies a user-approved error fix proposal after verifying (and auto-repairing if needed)
/// via the Self-Testing Harness, bumping the script version (`vN -> vN+1`) and saving a full revision.
#[allow(clippy::too_many_arguments)]
pub async fn accept_and_apply_fix_proposal(
    db: &Db,
    llm: &LlmClient,
    live_tg: Option<Arc<dyn TgGateway>>,
    fix_id: i64,
    limits: &SandboxLimits,
    max_attempts: usize,
) -> Result<GenerateResult> {
    let fix = db
        .get_fix_proposal(fix_id)
        .await?
        .with_context(|| format!("Fix proposal #{fix_id} not found"))?;
    if fix.status != "pending" {
        bail!("Fix proposal #{fix_id} is '{}' (not pending)", fix.status);
    }

    let script = db
        .get_script(fix.script_id)
        .await?
        .with_context(|| format!("Script #{} not found", fix.script_id))?;

    let mut current_code = fix.proposed_code.clone();
    let mut current_caps: Vec<String> =
        serde_json::from_str(&fix.proposed_capabilities_json).unwrap_or_else(|_| script.capabilities());
    let mut final_summary = fix.fix_summary.clone();

    let attempts_cap = max_attempts.clamp(1, 6);
    let mut repair_turns = vec![ChatTurn {
        role: Role::User,
        content: format!(
            "Verify and if needed repair this proposed fix for script #{} '{}' (trigger={}):\nDiagnosis: {}\nFix summary: {}\nCapabilities: {:?}\nCode:\n```js\n{}\n```",
            script.id, script.name, script.trigger_kind, fix.diagnosis_text, fix.fix_summary, current_caps, current_code
        ),
    }];

    let mut final_report: Option<HarnessReport> = None;

    for attempt in 1..=attempts_cap {
        let mut candidate = script.clone();
        candidate.code = current_code.clone();
        candidate.capabilities_json =
            serde_json::to_string(&current_caps).unwrap_or_else(|_| "[]".into());

        let h_started = Instant::now();
        let mut report =
            run_self_test_harness(&candidate, live_tg.clone(), db, llm, limits).await;
        report.attempts = attempt;
        report.repaired = attempt > 1;
        let _ = db
            .record_build_trace(&NewBuildTrace {
                entity_kind: "fix".into(),
                entity_id: Some(fix_id),
                stage: format!("fix_harness_attempt_{attempt}"),
                status: if report.passed { "ok" } else { "error" }.into(),
                provider: None,
                model: None,
                duration_ms: h_started.elapsed().as_millis() as i64,
                tokens: 0,
                reasoning_text: String::new(),
                log_text: format_harness_trace_log(&report),
            })
            .await;

        if report.passed || attempt == attempts_cap {
            final_report = Some(report);
            break;
        }

        let failure_details = report.failure_feedback();
        tracing::warn!(
            fix_id,
            attempt,
            failures = %failure_details,
            "Proposed error fix failed self-test harness; auto-repairing before version bump"
        );
        repair_turns.push(ChatTurn {
            role: Role::User,
            content: format!(
                "The proposed fix failed automated sandbox testing:\n{failure_details}\nReturn a corrected JSON object with diagnosis, fix_summary, capabilities, and code."
            ),
        });
        let (repaired, _tids) = call_fix_diagnosis_llm(
            db,
            llm,
            "error_fix_repair",
            Some(script.id),
            "fix",
            Some(fix_id),
            &script.trigger_kind,
            repair_turns.clone(),
        )
        .await?;
        current_code = repaired.code;
        if !repaired.capabilities.is_empty() {
            current_caps = repaired.capabilities;
        }
        if !repaired.fix_summary.trim().is_empty() {
            final_summary = repaired.fix_summary;
        }
    }

    let harness = final_report.expect("harness loop always runs at least once");
    if !harness.passed {
        bail!(
            "Proposed fix #{fix_id} failed self-test harness:\n{}",
            harness.failure_feedback()
        );
    }

    let caps_set = parse_capabilities(&current_caps)?;
    let warnings = crate::sandbox::capabilities::capability_warnings(&caps_set);
    let canonical_caps: Vec<String> = caps_set.iter().map(|c| c.as_str().to_string()).collect();

    let report_json = serde_json::to_string(&harness).ok();
    let updated_script = db
        .revise_script_with_meta(
            script.id,
            &ScriptUpdate {
                name: script.name.clone(),
                description: script.description.clone(),
                prompt: format!("{}\n\n[Fix #{}]: {}", script.prompt, fix_id, final_summary),
                code: current_code,
                trigger_kind: script.trigger_kind.clone(),
                cron_expr: script.cron_expr.clone(),
                match_regex: script.match_regex.clone(),
                capabilities: canonical_caps,
                max_writes_per_run: script.max_writes_per_run,
            },
            &format!("Fix #{fix_id}: {}", truncate_chars(&final_summary, 140)),
            "error_fix",
            report_json.as_deref(),
            true,
        )
        .await?;

    let _ = db.set_fix_proposal_status(fix_id, "accepted").await;
    let traces = db
        .list_build_traces(Some("fix"), Some(fix_id), 20)
        .await
        .unwrap_or_default();

    Ok(GenerateResult {
        script: updated_script,
        warnings,
        repaired: harness.repaired,
        harness,
        traces,
    })
}

#[allow(clippy::too_many_arguments)]
async fn call_fix_diagnosis_llm(
    db: &Db,
    llm: &LlmClient,
    purpose: &str,
    script_id: Option<i64>,
    entity_kind: &str,
    entity_id: Option<i64>,
    trigger_kind: &str,
    mut messages: Vec<ChatTurn>,
) -> Result<(DiagnosedFixSpec, Vec<i64>)> {
    let mut trace_ids = Vec::new();
    for attempt in 0..2 {
        let req = LlmRequest {
            system_prompt: ERROR_DIAGNOSIS_SYSTEM_PROMPT.to_string(),
            messages: messages.clone(),
            temperature: 0.2,
            max_output_tokens: 8192,
            json_mode: true,
        };
        let started = Instant::now();
        let resp = complete_and_record_llm(db, llm, purpose, script_id, &req).await?;
        let duration_ms = started.elapsed().as_millis() as i64;
        let cleaned = extract_json_object(&resp.text);
        match serde_json::from_str::<DiagnosedFixSpec>(cleaned) {
            Ok(spec) => {
                let cot = combine_cot(resp.reasoning.as_deref(), spec.reasoning.as_deref());
                if let Err(err) = parse_capabilities(&spec.capabilities) {
                    if let Ok(tid) = db
                        .record_build_trace(&NewBuildTrace {
                            entity_kind: entity_kind.into(),
                            entity_id,
                            stage: format!("{purpose}_attempt_{}", attempt + 1),
                            status: "error".into(),
                            provider: Some(llm.provider_name().into()),
                            model: Some(llm.model_name().into()),
                            duration_ms,
                            tokens: resp.total_tokens as i64,
                            reasoning_text: cot,
                            log_text: format!("Fix capability validation failed: {err}"),
                        })
                        .await
                    {
                        trace_ids.push(tid);
                    }
                    if attempt == 1 {
                        return Err(err);
                    }
                    messages.push(ChatTurn {
                        role: Role::Assistant,
                        content: resp.text,
                    });
                    messages.push(ChatTurn {
                        role: Role::User,
                        content: format!("Invalid capability: {err}. Return ONLY corrected JSON."),
                    });
                    continue;
                }
                if let Err(err) = validate_script(&spec.code, trigger_kind).await {
                    if let Ok(tid) = db
                        .record_build_trace(&NewBuildTrace {
                            entity_kind: entity_kind.into(),
                            entity_id,
                            stage: format!("{purpose}_attempt_{}", attempt + 1),
                            status: "error".into(),
                            provider: Some(llm.provider_name().into()),
                            model: Some(llm.model_name().into()),
                            duration_ms,
                            tokens: resp.total_tokens as i64,
                            reasoning_text: cot,
                            log_text: format!("Fix JS syntax validation failed: {err}"),
                        })
                        .await
                    {
                        trace_ids.push(tid);
                    }
                    if attempt == 1 {
                        return Err(err);
                    }
                    messages.push(ChatTurn {
                        role: Role::Assistant,
                        content: resp.text,
                    });
                    messages.push(ChatTurn {
                        role: Role::User,
                        content: format!(
                            "Proposed fix code failed syntax/entrypoint validation: {err}. Return ONLY corrected JSON."
                        ),
                    });
                    continue;
                }
                if let Ok(tid) = db
                    .record_build_trace(&NewBuildTrace {
                        entity_kind: entity_kind.into(),
                        entity_id,
                        stage: format!("{purpose}_attempt_{}", attempt + 1),
                        status: "ok".into(),
                        provider: Some(llm.provider_name().into()),
                        model: Some(llm.model_name().into()),
                        duration_ms,
                        tokens: resp.total_tokens as i64,
                        reasoning_text: cot,
                        log_text: format!("Diagnosis: {}\nFix: {}", spec.diagnosis, spec.fix_summary),
                    })
                    .await
                {
                    trace_ids.push(tid);
                }
                return Ok((spec, trace_ids));
            }
            Err(err) => {
                if let Ok(tid) = db
                    .record_build_trace(&NewBuildTrace {
                        entity_kind: entity_kind.into(),
                        entity_id,
                        stage: format!("{purpose}_attempt_{}", attempt + 1),
                        status: "error".into(),
                        provider: Some(llm.provider_name().into()),
                        model: Some(llm.model_name().into()),
                        duration_ms,
                        tokens: resp.total_tokens as i64,
                        reasoning_text: resp.reasoning.clone().unwrap_or_default(),
                        log_text: format!("Fix JSON parse failed: {err}"),
                    })
                    .await
                {
                    trace_ids.push(tid);
                }
                if attempt == 1 {
                    return Err(anyhow!("LLM did not return valid fix JSON: {err}"));
                }
                messages.push(ChatTurn {
                    role: Role::Assistant,
                    content: resp.text,
                });
                messages.push(ChatTurn {
                    role: Role::User,
                    content: format!("Invalid JSON ({err}). Return ONLY a valid JSON object."),
                });
            }
        }
    }
    unreachable!()
}

fn combine_cot(native: Option<&str>, json_reasoning: Option<&str>) -> String {
    match (
        native.map(str::trim).filter(|s| !s.is_empty()),
        json_reasoning.map(str::trim).filter(|s| !s.is_empty()),
    ) {
        (Some(a), Some(b)) if a == b => a.to_string(),
        (Some(a), Some(b)) => format!("[Model CoT]\n{a}\n\n[Summary]\n{b}"),
        (Some(a), None) => a.to_string(),
        (None, Some(b)) => b.to_string(),
        (None, None) => String::new(),
    }
}

fn format_harness_trace_log(report: &HarnessReport) -> String {
    let mut lines = Vec::new();
    for c in &report.checks {
        let tag = if c.ok { "PASS" } else { "FAIL" };
        lines.push(format!("[{tag}] {} ({}ms): {}", c.name, c.duration_ms, c.summary));
        if let Some(ref e) = c.error {
            lines.push(format!("  Error: {e}"));
        }
        if !c.logs.trim().is_empty() {
            lines.push(format!("  Sandbox logs:\n{}", truncate_chars(c.logs.trim(), 600)));
        }
        for act in &c.simulated_actions {
            lines.push(format!("  Action [{}]: {}", act.action, act.summary));
        }
    }
    lines.join("\n")
}

// ── Phase 4: On-Demand Self-Check on a Specific Message (.check) ─────────

/// Replays a script in isolated dry-run mode against a specific Telegram message
/// (e.g., the message the user replied to when invoking `.check`), inspects its
/// `match_regex`, live SandboxDB state, KV state, and recent runs, and asks the
/// LLM to compare Expected vs Actual behavior — automatically proposing a fix if
/// a mismatch or error is found.
#[allow(clippy::too_many_arguments)]
pub async fn self_check_script_on_message(
    db: &Db,
    llm: &LlmClient,
    tg: Arc<dyn TgGateway>,
    script: &ScriptRow,
    target_msg: &TgMessage,
    expected_note: Option<&str>,
    limits: &SandboxLimits,
) -> Result<SelfCheckResult> {
    let regex_matched = script
        .match_regex
        .as_deref()
        .and_then(|pat| Regex::new(pat).ok().map(|re| re.is_match(&target_msg.text)));

    let entry = match script.trigger_kind.as_str() {
        "on_message" | "hybrid" => EntryPoint::OnMessage,
        "cron" => EntryPoint::OnSchedule,
        _ => EntryPoint::Run,
    };

    let replay = execute_script(
        script,
        entry,
        Some(target_msg.clone()),
        true,
        limits.clone(),
        db.clone(),
        tg,
        llm.clone(),
    )
    .await;

    let state_snapshot = summarize_sandbox_state(db, script, limits).await;

    let regex_status = match (script.match_regex.as_deref(), regex_matched) {
        (Some(pat), Some(true)) => format!("MATCHED regex /{pat}/"),
        (Some(pat), Some(false)) => format!(
            "DID NOT MATCH regex /{pat}/ (IMPORTANT: in live on_message execution, the host runner would skip this message BEFORE calling onMessage! Replay below still invoked onMessage directly so you can inspect both the regex and the handler logic.)"
        ),
        (Some(pat), None) => format!("INVALID regex /{pat}/"),
        (None, _) => "No match_regex configured (all non-bot messages in scope reach onMessage)".to_string(),
    };

    let actions_summary = if replay.actions.is_empty() {
        "(none — no Telegram/DB/KV/LLM actions recorded during replay)".to_string()
    } else {
        replay
            .actions
            .iter()
            .take(20)
            .map(|a| {
                let tag = if a.simulated { "[sim]" } else { "[real]" };
                format!("- {tag} {}: {}", a.action, truncate_chars(&a.summary, 200))
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let replay_logs = if replay.logs.trim().is_empty() {
        "(no logs)".to_string()
    } else {
        truncate_chars(replay.logs.trim(), 1200)
    };

    let target_msg_json = serde_json::to_string_pretty(target_msg)
        .unwrap_or_else(|_| format!("{{\"id\":{},\"text\":{:?}}}", target_msg.id, target_msg.text));

    let forwarded_note = if target_msg.is_forwarded {
        "\n\nIMPORTANT: This message is a FORWARDED message (is_forwarded=true). The live tgfucina host runtime strictly ignores all forwarded messages and will NEVER trigger commands or onMessage scripts on them."
    } else {
        ""
    };

    let note_block = expected_note
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|n| format!("\n\nUser's note on expected behavior:\n{n}"))
        .unwrap_or_default();

    let user_prompt = format!(
        "Script #{id} '{name}' (v{ver}, status={status}, trigger={trig}, caps={caps})\n\
        Original user requirements:\n{prompt}\n\n\
        Current code:\n```js\n{code}\n```\n\n\
        Target message the user replied to:\n```json\n{msg_json}\n```{forwarded_note}\n\n\
        Pre-filter match_regex check:\n{regex_status}\n\n\
        Isolated dry-run replay result (entrypoint={entry_name}, ok={ok}, duration={ms}ms):\n\
        Error: {err}\n\
        Actions:\n{actions}\n\
        Logs:\n{logs}\n\n\
        Live SandboxDB / KV / Recent Runs snapshot:\n{state}{note_block}\n\n\
        Analyze what the script SHOULD have done vs what it ACTUALLY did on this message, and return ONLY the JSON verdict.",
        id = script.id,
        name = script.name,
        ver = script.version,
        status = script.status,
        trig = script.trigger_kind,
        caps = script.capabilities_json,
        prompt = truncate_chars(&script.prompt, 1200),
        code = script.code,
        msg_json = target_msg_json,
        regex_status = regex_status,
        entry_name = entry.js_name(),
        ok = replay.ok,
        ms = replay.duration_ms,
        err = replay.error.as_deref().unwrap_or("none"),
        actions = actions_summary,
        logs = replay_logs,
        state = state_snapshot,
        note_block = note_block,
    );

    let mut messages = vec![ChatTurn {
        role: Role::User,
        content: user_prompt.clone(),
    }];

    let mut parsed: Option<(SelfCheckSpec, String, i64, u64)> = None;
    let mut last_err = String::new();

    for attempt in 0..2 {
        let req = LlmRequest {
            system_prompt: SELF_CHECK_SYSTEM_PROMPT.to_string(),
            messages: messages.clone(),
            temperature: 0.2,
            max_output_tokens: 4096,
            json_mode: true,
        };
        let started = Instant::now();
        let resp = complete_and_record_llm(db, llm, "script_self_check", Some(script.id), &req).await?;
        let elapsed_ms = started.elapsed().as_millis() as i64;
        let cleaned = extract_json_object(&resp.text);
        match serde_json::from_str::<SelfCheckSpec>(cleaned) {
            Ok(spec) => {
                let cot = combine_cot(resp.reasoning.as_deref(), spec.reasoning.as_deref());
                parsed = Some((spec, cot, elapsed_ms, resp.total_tokens));
                break;
            }
            Err(err) => {
                last_err = err.to_string();
                if attempt == 0 {
                    messages.push(ChatTurn {
                        role: Role::Assistant,
                        content: resp.text,
                    });
                    messages.push(ChatTurn {
                        role: Role::User,
                        content: format!(
                            "Invalid JSON ({err}). Return ONLY a valid JSON object matching the self-check schema."
                        ),
                    });
                }
            }
        }
    }

    let (spec, cot, llm_ms, total_tokens) =
        parsed.ok_or_else(|| anyhow!("LLM did not return valid self-check JSON: {last_err}"))?;

    let verdict = match spec.verdict.trim().to_lowercase().as_str() {
        "pass" => "pass".to_string(),
        "error" => "error".to_string(),
        _ => "mismatch".to_string(),
    };

    let trace_log = format!(
        "Self-check msg #{} on script #{} '{}' (v{})\nVerdict: {}\nRegex: {:?}\nReplay ok: {} ({}ms, {} actions)\nExpected: {}\nActual: {}{}",
        target_msg.id,
        script.id,
        script.name,
        script.version,
        verdict,
        regex_matched,
        replay.ok,
        replay.duration_ms,
        replay.actions.len(),
        spec.expected.trim(),
        spec.actual.trim(),
        if spec.diagnosis.trim().is_empty() {
            String::new()
        } else {
            format!("\nDiagnosis: {}", spec.diagnosis.trim())
        }
    );

    let trace_id = db
        .record_build_trace(&NewBuildTrace {
            entity_kind: "script".into(),
            entity_id: Some(script.id),
            stage: "self_check".into(),
            status: if verdict == "pass" { "ok" } else { "error" }.into(),
            provider: Some(llm.provider_name().into()),
            model: Some(llm.model_name().into()),
            duration_ms: llm_ms,
            tokens: total_tokens as i64,
            reasoning_text: cot.clone(),
            log_text: trace_log,
        })
        .await
        .ok();

    let mut fix_proposal = None;
    if spec.needs_fix && !spec.code.trim().is_empty() {
        let candidate_caps = if spec.capabilities.is_empty() {
            script.capabilities()
        } else {
            spec.capabilities.clone()
        };
        if let Ok(caps_set) = parse_capabilities(&candidate_caps) {
            if validate_script(&spec.code, &script.trigger_kind)
                .await
                .is_ok()
            {
                let canonical_caps: Vec<String> =
                    caps_set.iter().map(|c| c.as_str().to_string()).collect();
                let summary = if spec.fix_summary.trim().is_empty() {
                    format!(
                        "Fix {} detected by .check on msg #{}",
                        verdict, target_msg.id
                    )
                } else {
                    spec.fix_summary.trim().to_string()
                };
                let diag = if spec.diagnosis.trim().is_empty() {
                    spec.actual.trim().to_string()
                } else {
                    spec.diagnosis.trim().to_string()
                };
                let err_summary = format!(
                    ".check on msg #{}: {} — {}",
                    target_msg.id,
                    verdict,
                    truncate_chars(&diag, 280)
                );
                let history = serde_json::to_string(&vec![
                    PromptTurnRecord {
                        role: "user".into(),
                        text: user_prompt,
                    },
                    PromptTurnRecord {
                        role: "assistant".into(),
                        text: serde_json::to_string(&spec).unwrap_or_default(),
                    },
                ])
                .unwrap_or_else(|_| "[]".into());

                if let Ok(fp) = db
                    .create_fix_proposal(&NewFixProposal {
                        script_id: script.id,
                        run_id: None,
                        from_version: script.version,
                        chat_id: script.chat_id,
                        thread_id: script.thread_id,
                        error_summary: truncate_chars(&err_summary, 400),
                        diagnosis_text: diag,
                        fix_summary: summary,
                        proposed_code: spec.code.clone(),
                        proposed_capabilities: canonical_caps,
                        steering_history_json: history,
                    })
                    .await
                {
                    fix_proposal = Some(fp);
                }
            }
        }
    }

    Ok(SelfCheckResult {
        script: script.clone(),
        target_msg_id: target_msg.id,
        regex_matched,
        replay,
        verdict,
        expected: spec.expected.trim().to_string(),
        actual: spec.actual.trim().to_string(),
        diagnosis: spec.diagnosis.trim().to_string(),
        reasoning: cot,
        fix_proposal,
        trace_id,
    })
}

async fn summarize_sandbox_state(
    db: &Db,
    script: &ScriptRow,
    limits: &SandboxLimits,
) -> String {
    let mut sections = Vec::new();

    match SandboxDb::inspect_stats(&limits.sandbox_db_dir, script.id, limits.sandbox_db_max_mb)
        .await
    {
        Ok(stats) if !stats.tables.is_empty() => {
            let mut db_lines = vec![format!(
                "SandboxDB ({} bytes, {} table(s)):",
                stats.size_bytes,
                stats.tables.len()
            )];
            let reader = SandboxDb::open_for_script(
                &limits.sandbox_db_dir,
                script.id,
                limits.sandbox_db_max_mb,
                true,
            )
            .await
            .ok();
            for t in stats.tables.iter().take(5) {
                db_lines.push(format!("- Table '{}' ({} rows)", t.name, t.row_count));
                if let Some(ref sdb) = reader {
                    if let Ok(rows) = sdb.preview_table(&t.name, 5).await {
                        if !rows.is_empty() {
                            let preview = serde_json::to_string(&rows).unwrap_or_default();
                            db_lines.push(format!(
                                "  Sample rows: {}",
                                truncate_chars(&preview, 400)
                            ));
                        }
                    }
                }
            }
            sections.push(db_lines.join("\n"));
        }
        _ => sections.push("SandboxDB: (empty / no tables yet)".to_string()),
    }

    if let Ok(kvs) = db.kv_list(script.id, None).await {
        if !kvs.is_empty() {
            let kv_lines: Vec<String> = kvs
                .into_iter()
                .take(10)
                .map(|kv| format!("- {} = {}", kv.key, truncate_chars(&kv.value_json, 120)))
                .collect();
            sections.push(format!("KV Store:\n{}", kv_lines.join("\n")));
        }
    }

    if let Ok(runs) = db.list_script_runs(script.id, 5).await {
        if !runs.is_empty() {
            let run_lines: Vec<String> = runs
                .into_iter()
                .map(|r| {
                    format!(
                        "- Run #{} ({}, dry_run={}): status={}, err={:?}, logs={}",
                        r.id,
                        r.trigger_source,
                        r.dry_run != 0,
                        r.status,
                        r.error_message,
                        truncate_chars(&r.logs_text, 140)
                    )
                })
                .collect();
            sections.push(format!("Recent Runs:\n{}", run_lines.join("\n")));
        } else {
            sections.push("Recent Runs: (none yet)".to_string());
        }
    } else {
        sections.push("Recent Runs: (none yet)".to_string());
    }

    sections.join("\n\n")
}

// ── Phase 5: Read-Only Natural-Language Questioning Mode (.ask / .q) ─────

/// Answers natural-language questions about one or all scripts using grounded
/// metadata (resolved chat/topic scope, status, triggers, capabilities, JS code,
/// SandboxDB/KV state, recent runs, pending fixes) without mutating any state.
#[allow(clippy::too_many_arguments)]
pub async fn ask_about_scripts(
    db: &Db,
    llm: &LlmClient,
    script_id: Option<i64>,
    current_chat_id: Option<i64>,
    current_thread_id: Option<i64>,
    question: &str,
    replied_msg: Option<&TgMessage>,
    limits: &SandboxLimits,
) -> Result<AskResult> {
    let q = question.trim();
    if q.is_empty() {
        bail!("Question must not be empty");
    }

    let all_scripts = db.list_scripts().await?;

    let focused_scripts: Vec<ScriptRow> = if let Some(id) = script_id {
        let s = db
            .get_script(id)
            .await?
            .with_context(|| format!("Script #{id} not found"))?;
        vec![s]
    } else if let Some(cid) = current_chat_id {
        let exact: Vec<ScriptRow> = all_scripts
            .iter()
            .filter(|s| s.chat_id == cid && s.thread_id == current_thread_id)
            .cloned()
            .collect();
        if !exact.is_empty() {
            exact.into_iter().take(3).collect()
        } else {
            let chat_wide: Vec<ScriptRow> = all_scripts
                .iter()
                .filter(|s| s.chat_id == cid && s.thread_id.is_none())
                .cloned()
                .collect();
            if !chat_wide.is_empty() {
                chat_wide.into_iter().take(3).collect()
            } else if all_scripts.len() <= 2 {
                all_scripts.clone()
            } else {
                Vec::new()
            }
        }
    } else if all_scripts.len() <= 2 {
        all_scripts.clone()
    } else {
        Vec::new()
    };

    let focused_script_ids: Vec<i64> = focused_scripts.iter().map(|s| s.id).collect();

    // Compact catalog of all scripts with resolved chat/topic names
    let mut catalog_lines = Vec::new();
    for s in all_scripts.iter().take(25) {
        let scope_str = format_scope_one_line(db, s.chat_id, s.thread_id).await;
        catalog_lines.push(format!(
            "- #{} '{}' (v{}, status={}, trigger={}, cron={:?}, regex={:?}, caps={}, scope={}): {}",
            s.id,
            s.name,
            s.version,
            s.status,
            s.trigger_kind,
            s.cron_expr,
            s.match_regex,
            s.capabilities_json,
            scope_str,
            truncate_chars(&s.description, 160),
        ));
    }
    let catalog_block = if catalog_lines.is_empty() {
        "(No scripts exist yet.)".to_string()
    } else {
        catalog_lines.join("\n")
    };

    let pending_fixes = db.list_fix_proposals(20).await.unwrap_or_default();

    // Detailed inspection for focused script(s)
    let mut detail_blocks = Vec::new();
    for s in &focused_scripts {
        let scope_ctx = format_scope_context(db, s.chat_id, s.thread_id)
            .await
            .unwrap_or_else(|_| format!("chat_id={}, thread_id={:?}", s.chat_id, s.thread_id));
        let state = summarize_sandbox_state(db, s, limits).await;
        let script_fixes: Vec<String> = pending_fixes
            .iter()
            .filter(|f| f.script_id == s.id && f.status == "pending")
            .map(|f| format!("- Pending Fix #F{}: {}", f.id, truncate_chars(&f.fix_summary, 160)))
            .collect();
        let fixes_block = if script_fixes.is_empty() {
            "None".to_string()
        } else {
            script_fixes.join("\n")
        };

        detail_blocks.push(format!(
            "=== Script #{id} '{name}' (v{ver}) ===\n\
            Status: {status} (consecutive_errors={errs}, last_run_at={last_run:?}, next_run_at={next_run:?}, created_at={created})\n\
            {scope_ctx}\n\
            Trigger: {trig} | cron_expr: {cron:?} | match_regex: {regex:?} | max_writes_per_run: {max_w}\n\
            Capabilities: {caps}\n\
            Pending fixes:\n{fixes}\n\
            Original prompt:\n{prompt}\n\
            JavaScript code:\n```js\n{code}\n```\n\
            Runtime state:\n{state}",
            id = s.id,
            name = s.name,
            ver = s.version,
            status = s.status,
            errs = s.consecutive_errors,
            last_run = s.last_run_at,
            next_run = s.next_run_at,
            created = s.created_at,
            scope_ctx = scope_ctx,
            trig = s.trigger_kind,
            cron = s.cron_expr,
            regex = s.match_regex,
            max_w = s.max_writes_per_run,
            caps = s.capabilities_json,
            fixes = fixes_block,
            prompt = truncate_chars(&s.prompt, 800),
            code = truncate_chars(&s.code, 6000),
            state = state,
        ));
    }

    let current_ctx_block = match current_chat_id {
        Some(cid) => {
            let s = format_scope_context(db, cid, current_thread_id)
                .await
                .unwrap_or_else(|_| format!("chat_id={cid}, thread_id={current_thread_id:?}"));
            format!("User asked from:\n{s}\n\n")
        }
        None => String::new(),
    };

    let reply_block = format_reply_context(replied_msg);
    let details_section = if detail_blocks.is_empty() {
        String::new()
    } else {
        format!("\n\nDetailed Script Inspection:\n{}", detail_blocks.join("\n\n"))
    };

    let user_prompt = format!(
        "{current_ctx_block}All Scripts Catalog:\n{catalog_block}{details_section}{reply_block}\n\nUser Question:\n{q}"
    );

    let req = LlmRequest {
        system_prompt: ASK_SYSTEM_PROMPT.to_string(),
        messages: vec![ChatTurn {
            role: Role::User,
            content: user_prompt,
        }],
        temperature: 0.2,
        max_output_tokens: 2048,
        json_mode: true,
    };

    let started = Instant::now();
    let resp = complete_and_record_llm(
        db,
        llm,
        "script_ask",
        focused_script_ids.first().copied(),
        &req,
    )
    .await?;
    let elapsed_ms = started.elapsed().as_millis() as i64;

    let cleaned = extract_json_object(&resp.text);
    let (answer, cot) = match serde_json::from_str::<AskSpec>(cleaned) {
        Ok(spec) => (
            spec.answer.trim().to_string(),
            combine_cot(resp.reasoning.as_deref(), spec.reasoning.as_deref()),
        ),
        Err(_) => (
            resp.text.trim().to_string(),
            resp.reasoning.clone().unwrap_or_default(),
        ),
    };

    if answer.is_empty() {
        bail!("LLM returned an empty answer");
    }

    let (entity_kind, entity_id) = if focused_script_ids.len() == 1 {
        ("script", Some(focused_script_ids[0]))
    } else {
        ("ask", focused_script_ids.first().copied())
    };

    let trace_id = db
        .record_build_trace(&NewBuildTrace {
            entity_kind: entity_kind.into(),
            entity_id,
            stage: "ask".into(),
            status: "ok".into(),
            provider: Some(llm.provider_name().into()),
            model: Some(llm.model_name().into()),
            duration_ms: elapsed_ms,
            tokens: resp.total_tokens as i64,
            reasoning_text: cot.clone(),
            log_text: format!(
                "Q: {}\nFocused scripts: {:?}\nA: {}",
                truncate_chars(q, 240),
                focused_script_ids,
                truncate_chars(&answer, 500)
            ),
        })
        .await
        .ok();

    Ok(AskResult {
        question: q.to_string(),
        focused_script_ids,
        answer,
        reasoning: cot,
        trace_id,
    })
}

async fn format_scope_one_line(db: &Db, chat_id: i64, thread_id: Option<i64>) -> String {
    let chat_label = db
        .get_chat(chat_id)
        .await
        .ok()
        .flatten()
        .map(|c| format!("{} [{}] ({chat_id})", c.title, c.chat_type))
        .unwrap_or_else(|| format!("chat {chat_id}"));
    let topic_label = match thread_id {
        Some(tid) if tid > 0 => db
            .get_topic(chat_id, tid)
            .await
            .ok()
            .flatten()
            .map(|t| format!("topic '{}' (#{tid})", t.title))
            .unwrap_or_else(|| format!("topic #{tid}")),
        Some(_) => "General topic (#0)".to_string(),
        None => "all topics in chat".to_string(),
    };
    format!("{chat_label} / {topic_label}")
}

// ── Helpers ──────────────────────────────────────────────────────────────

async fn format_scope_context(db: &Db, chat_id: i64, thread_id: Option<i64>) -> Result<String> {
    let chat_meta = db.get_chat(chat_id).await?;
    let topic_meta = match thread_id {
        Some(tid) => db.get_topic(chat_id, tid).await?,
        None => None,
    };
    Ok(format!(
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
    ))
}

fn format_reply_context(replied_msg: Option<&TgMessage>) -> String {
    let Some(m) = replied_msg else {
        return String::new();
    };
    let rx = if m.reactions.is_empty() {
        "none".to_string()
    } else {
        m.reactions
            .iter()
            .map(|r| format!("{}x{}", r.emoji, r.count))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "\n\nReplied-to message context (msg_id={}):\n- Sender: {} (username={:?}, is_bot={})\n- Text: {}\n- Reactions: {}",
        m.id,
        m.sender_name,
        m.sender_username,
        m.sender_is_bot,
        truncate_chars(&m.text, 600),
        rx
    )
}

async fn complete_and_record_llm(
    db: &Db,
    llm: &LlmClient,
    purpose: &str,
    script_id: Option<i64>,
    req: &LlmRequest,
) -> Result<crate::llm::LlmResponse> {
    let started = Instant::now();
    match llm.complete(req).await {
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
            Ok(r)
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
            Err(anyhow!(err))
        }
    }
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

    // Validate capabilities (rejects delete_message & unknown caps)
    let _ = parse_capabilities(&spec.capabilities)?;

    // Validate cron if required or present
    if matches!(spec.trigger_kind.as_str(), "cron" | "hybrid") {
        let expr = spec
            .cron_expr
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                anyhow!(
                    "cron_expr is required when trigger_kind is '{}'",
                    spec.trigger_kind
                )
            })?;
        spec.cron_expr = Some(normalize_and_validate_cron(expr)?);
    } else if let Some(expr) = spec
        .cron_expr
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        spec.cron_expr = Some(normalize_and_validate_cron(expr)?);
    } else {
        spec.cron_expr = None;
    }

    // Validate optional match_regex
    if let Some(re) = spec
        .match_regex
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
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
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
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
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_limits() -> SandboxLimits {
        SandboxLimits {
            memory_limit_bytes: 16 * 1024 * 1024,
            timeout: Duration::from_secs(5),
            max_writes: 5,
            daily_llm_call_limit: 5,
            sandbox_db_dir: std::env::temp_dir().join("tgfucina_gen_test_sandboxes"),
            sandbox_db_max_mb: 2,
        }
    }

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
    async fn proposal_steer_implement_harness_catches_runtime_error_and_repairs() {
        let server = MockServer::start().await;

        // 1. Initial natural-language proposal
        let prop1 = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "title": "Score Tracker",
                        "summary": "Tracks user message scores in its own SQLite database.",
                        "trigger_kind": "one_shot",
                        "schedule_or_filter": "Manual run",
                        "reads": "Recent messages in topic",
                        "storage": "Own SQLite DB (scores table)",
                        "actions": "Posts stamped leaderboard message",
                        "ai_cost": "None",
                        "capabilities": ["read_history", "db_storage", "send_message"]
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 30, "completion_tokens": 25, "total_tokens": 55 }
        });

        // 2. Steered natural-language proposal
        let prop2 = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "title": "Top 5 Score Tracker",
                        "summary": "Tracks top 5 user scores in SQLite and escapes names.",
                        "trigger_kind": "one_shot",
                        "schedule_or_filter": "Manual run",
                        "reads": "Recent messages in topic",
                        "storage": "Own SQLite DB (scores table)",
                        "actions": "Posts stamped top-5 message",
                        "ai_cost": "None",
                        "capabilities": ["read_history", "db_storage", "send_message"]
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 40, "completion_tokens": 30, "total_tokens": 70 }
        });

        // 3. First JS attempt: valid syntax, but crashes at runtime with TypeError on empty chat (msgs[0].sender_name)
        let bad_runtime_js = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "name": "score-tracker",
                        "description": "Tracks top 5 scores",
                        "trigger_kind": "one_shot",
                        "capabilities": ["read_history", "db_storage", "send_message"],
                        "code": "async function run(ctx) { const msgs = await tg.getMessages({ limit: 10 }); await tg.sendMessage('Leader: ' + msgs[0].sender_name); }"
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 60, "completion_tokens": 30, "total_tokens": 90 }
        });

        // 4. Repaired JS: uses per-sandbox SQLite DB, guards empty chat, escapes HTML
        let good_js = serde_json::json!({
            "choices": [{
                "message": {
                    "reasoning_content": "Empty chat caused msgs[0] to be undefined; guarding msgs.length and escaping names.",
                    "content": serde_json::json!({
                        "reasoning": "Added empty guard and CREATE TABLE IF NOT EXISTS.",
                        "name": "score-tracker",
                        "description": "Tracks top 5 scores",
                        "trigger_kind": "one_shot",
                        "capabilities": ["read_history", "db_storage", "send_message"],
                        "code": "async function run(ctx) { await db.exec('CREATE TABLE IF NOT EXISTS scores (name TEXT PRIMARY KEY, pts INTEGER)'); const msgs = await tg.getMessages({ limit: 10 }); if (!msgs.length) return; for (const m of msgs) { await db.exec('INSERT INTO scores (name, pts) VALUES (?, 1) ON CONFLICT(name) DO UPDATE SET pts = pts + 1', [m.sender_name]); } const rows = await db.query('SELECT name, pts FROM scores ORDER BY pts DESC LIMIT 5'); const body = rows.map(r => escapeHtml(r.name) + ': ' + r.pts).join('\\n'); await tg.sendMessage('<b>Top 5</b>\\n' + body); }"
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 90, "completion_tokens": 60, "total_tokens": 150 }
        });

        for payload in [prop1, prop2, bad_runtime_js, good_js] {
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .respond_with(ResponseTemplate::new(200).set_body_json(payload))
                .up_to_n_times(1)
                .mount(&server)
                .await;
        }

        let db = Db::connect("sqlite::memory:").await.unwrap();
        let llm = LlmClient::new(
            "openai",
            "gpt-4o-mini".into(),
            "sk-test".into(),
            Some(server.uri()),
            false,
        )
        .unwrap();

        let p = create_script_proposal(&db, &llm, -100123, Some(42), "Track scores", None)
            .await
            .unwrap();
        assert_eq!(p.proposal.status, "pending");

        let p2 = steer_script_proposal(&db, &llm, p.proposal.id, "Limit to top 5", None)
            .await
            .unwrap();
        assert!(p2.spec.title.contains("Top 5"));

        let built = implement_proposal(
            &db,
            &llm,
            None,
            p.proposal.id,
            5,
            &test_limits(),
            3,
        )
        .await
        .unwrap();

        assert!(built.harness.passed, "harness failed: {:?}", built.harness);
        assert!(built.repaired, "expected harness to catch empty-chat TypeError and self-repair");
        assert_eq!(built.harness.attempts, 2);
        assert_eq!(built.script.status, "draft");
        assert_eq!(built.script.version, 1);
        assert!(built.traces.len() >= 4, "expected synth + harness traces for both attempts");
        assert!(built
            .traces
            .iter()
            .any(|t| t.reasoning_text.contains("Empty chat caused msgs[0]")));
    }

    #[tokio::test]
    async fn runtime_error_diagnosis_and_user_accepted_fix_bumps_version() {
        let server = MockServer::start().await;

        let fix_payload = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "diagnosis": "The script indexed msgs[0] without checking whether the array is empty.",
                        "fix_summary": "Guard empty message history before reading msgs[0].",
                        "capabilities": ["read_history", "send_message"],
                        "code": "async function run(ctx) { const msgs = await tg.getMessages({ limit: 5 }); if (!msgs.length) return; await tg.sendMessage('First: ' + escapeHtml(msgs[0].sender_name)); }"
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90 }
        });

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(fix_payload))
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

        let s = db
            .create_script(&NewScript {
                name: "crasher".into(),
                description: "crashes on empty".into(),
                prompt: "read first".into(),
                code: "async function run(ctx) { const msgs = await tg.getMessages(); await tg.sendMessage(msgs[0].sender_name); }".into(),
                chat_id: -100123,
                thread_id: Some(7),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["read_history".into(), "send_message".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();
        let s = db.approve_script(s.id, None).await.unwrap();
        assert_eq!(s.version, 1);

        let fix_prop = diagnose_error_and_propose_fix(
            &db,
            &llm,
            &s,
            None,
            "manual",
            "TypeError: cannot read property 'sender_name' of undefined",
            "",
        )
        .await
        .unwrap();
        assert_eq!(fix_prop.status, "pending");

        let applied = accept_and_apply_fix_proposal(
            &db,
            &llm,
            None,
            fix_prop.id,
            &test_limits(),
            3,
        )
        .await
        .unwrap();

        assert!(applied.harness.passed);
        assert_eq!(applied.script.version, 2);
        assert_eq!(applied.script.status, "active");
        let revs = db.list_script_revisions(s.id).await.unwrap();
        assert_eq!(revs.len(), 2);
        assert_eq!(revs[0].change_source, "error_fix");

        // Rollback to v1 creates v3
        let rolled = db.rollback_script_to_version(s.id, 1).await.unwrap();
        assert_eq!(rolled.version, 3);
        assert_eq!(rolled.status, "draft");
    }

    #[tokio::test]
    async fn self_check_detects_outgoing_skip_mismatch_and_creates_fix_proposal() {
        let server = MockServer::start().await;

        let check_payload = serde_json::json!({
            "choices": [{
                "message": {
                    "reasoning": "The target message has outgoing=true and the script immediately returns when msg.outgoing is true.",
                    "content": serde_json::json!({
                        "reasoning": "Script skipped owner's score because of msg.outgoing guard.",
                        "verdict": "mismatch",
                        "expected": "Should parse the Countryle score 3 and save it to SQLite, then react with 🤖.",
                        "actual": "Exited immediately with zero actions because `if (msg.outgoing) return;` skipped the owner's own message.",
                        "needs_fix": true,
                        "diagnosis": "The script returned early on `ctx.message.outgoing`, ignoring the owner's own game score messages.",
                        "fix_summary": "Remove the `msg.outgoing` early return so owner scores are tracked too.",
                        "capabilities": ["db_storage", "react"],
                        "code": "async function onMessage(ctx) { const msg = ctx.message; if (!msg || msg.sender_is_bot) return; const m = /#countryle\\s+(\\d+)/i.exec(msg.text || ''); if (!m) return; await db.exec('CREATE TABLE IF NOT EXISTS scores (user TEXT, score INTEGER)'); await db.exec('INSERT INTO scores (user, score) VALUES (?, ?)', [msg.sender_name, Number(m[1])]); await tg.react(msg.id); }"
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 80, "completion_tokens": 65, "total_tokens": 145 }
        });

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(check_payload))
            .mount(&server)
            .await;

        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(crate::tg::MockTgGateway::new());
        let llm = LlmClient::new(
            "openai",
            "gpt-4o-mini".into(),
            "sk-test".into(),
            Some(server.uri()),
            false,
        )
        .unwrap();

        let s = db
            .create_script(&NewScript {
                name: "countryle-tracker".into(),
                description: "Tracks Countryle scores".into(),
                prompt: "Track #countryle scores in this topic".into(),
                code: "async function onMessage(ctx) { const msg = ctx.message; if (!msg || msg.outgoing || msg.sender_is_bot) return; await tg.react(msg.id); }".into(),
                chat_id: -100123,
                thread_id: Some(16),
                trigger_kind: "on_message".into(),
                cron_expr: None,
                match_regex: Some("(?i)#countryle".into()),
                capabilities: vec!["db_storage".into(), "react".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();

        let target_msg = TgMessage {
            id: 555,
            chat_id: -100123,
            thread_id: 16,
            sender_id: Some(95056116),
            sender_name: "Fabio".into(),
            sender_username: Some("Fabietto15".into()),
            sender_is_bot: false,
            text: "#countryle 3\n🟩🟩🟩".into(),
            date_unix: Utc::now().timestamp(),
            outgoing: true,
            is_forwarded: false,
            reply_to_msg_id: None,
            reactions: vec![],
        };

        let res = self_check_script_on_message(
            &db,
            &llm,
            tg,
            &s,
            &target_msg,
            Some("Should have recorded my Countryle score of 3"),
            &test_limits(),
        )
        .await
        .unwrap();

        assert_eq!(res.verdict, "mismatch");
        assert_eq!(res.regex_matched, Some(true));
        assert!(res.replay.ok);
        assert!(res.replay.actions.is_empty(), "buggy script should have taken 0 actions");
        assert!(res.reasoning.contains("outgoing=true"));
        assert!(res.trace_id.is_some());
        let fp = res.fix_proposal.expect("expected automatic fix proposal");
        assert_eq!(fp.status, "pending");
        assert!(fp.fix_summary.contains("msg.outgoing"));

        let traces = db.list_build_traces(Some("script"), Some(s.id), 10).await.unwrap();
        assert!(traces.iter().any(|t| t.stage == "self_check"));
    }

    #[tokio::test]
    async fn ask_about_scripts_answers_scope_and_records_trace() {
        let server = MockServer::start().await;

        let ask_payload = serde_json::json!({
            "choices": [{
                "message": {
                    "reasoning": "Checked script #1 chat_id=-100500, thread_id=16, status=active.",
                    "content": serde_json::json!({
                        "reasoning": "Verified Rust scope lock and active status.",
                        "answer": "Script #1 (countryle-tracker) is active and locked strictly to topic 'Games' (#16) inside 'My Group' (-100500). It cannot run in any other chat or topic, and ignores forwarded messages."
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 70, "completion_tokens": 45, "total_tokens": 115 }
        });

        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ask_payload))
            .mount(&server)
            .await;

        let db = Db::connect("sqlite::memory:").await.unwrap();
        db.upsert_chat(-100500, None, "supergroup", "My Group", None, true)
            .await
            .unwrap();
        db.upsert_topic(-100500, 16, "Games").await.unwrap();

        let s = db
            .create_script(&NewScript {
                name: "countryle-tracker".into(),
                description: "Tracks Countryle scores".into(),
                prompt: "Track #countryle scores".into(),
                code: "async function onMessage(ctx) { await tg.react(ctx.message.id, '🔥'); }".into(),
                chat_id: -100500,
                thread_id: Some(16),
                trigger_kind: "on_message".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["react".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();
        let _ = db.approve_script(s.id, None).await.unwrap();

        let llm = LlmClient::new(
            "openai",
            "gpt-4o-mini".into(),
            "sk-test".into(),
            Some(server.uri()),
            false,
        )
        .unwrap();

        let res = ask_about_scripts(
            &db,
            &llm,
            None,
            Some(-100500),
            Some(16),
            "Where is this script able to run?",
            None,
            &test_limits(),
        )
        .await
        .unwrap();

        assert_eq!(res.focused_script_ids, vec![s.id]);
        assert!(res.answer.contains("Games"));
        assert!(res.reasoning.contains("thread_id=16"));
        assert!(res.trace_id.is_some());
        let traces = db.list_build_traces(Some("script"), Some(s.id), 10).await.unwrap();
        assert!(traces.iter().any(|t| t.stage == "ask"));
    }
}
