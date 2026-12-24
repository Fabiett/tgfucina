use crate::db::{
    BuildTraceRow, Db, FixProposalRow, NewBuildTrace, NewFixProposal, NewLlmUsage, NewProposal,
    NewScript, ProposalRow, ScriptRow, ScriptScopeRow, ScriptUpdate,
};
use crate::format::{escape_html, truncate_chars};
use crate::harness::{run_self_test_harness, run_self_test_harness_with_fixtures, HarnessReport};
use crate::llm::{ChatTurn, LlmClient, LlmRequest, Role};
use crate::sandbox::capabilities::parse_capabilities;
use crate::sandbox::db::SandboxDb;
use crate::sandbox::{
    execute_script_in_scope, validate_script, EntryPoint, ExecutionResult, SandboxLimits,
};
use crate::tg::{HistoryQuery, ScriptScope, TgGateway, TgMessage, TgReactionCount};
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
  "capabilities": ["read_history", "send_message", "react", "notify_owner", "kv_storage", "db_storage", "llm_call"],
  "recommended_runner": "userbot:silent | userbot:active | bot:<alias>",
  "risk_summary": "1 concise sentence summarizing triggers, public actions, and risks (especially if userbot:active)",
  "retrieval_plan": {
    "reason": "1 concise sentence explaining what real group message examples would help implement/test this accurately (or empty string if none needed)",
    "queries": ["up to 4 short Telegram search keywords/hashtags/commands like '#Countryle', 'Guessed in', '!scores'"],
    "recent_limit": 60,
    "max_samples": 10
  }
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

const MAX_ASK_TOOL_ROUNDS: usize = 5;

const ASK_SYSTEM_PROMPT: &str = r#"You are tgfucina's read-only assistant with live READ-ONLY access to Telegram MTProto APIs and script metadata/SandboxDBs.
You answer the user's questions about Telegram chats, channels, groups, forum topics, recent/searched messages, OR any script (where/when it can run, its scopes, triggers, capabilities, code, DB/KV state, and runs).

You MUST reply with ONLY a valid JSON object matching ONE of these two exact schemas (no markdown fences, no commentary outside JSON):

1) When you need live read-only data from Telegram or a script's SandboxDB:
{
  "reasoning": "Why you are calling this read-only tool.",
  "tool_call": {
    "name": "list_dialogs" | "list_forum_topics" | "get_messages" | "get_message" | "search_messages" | "get_script_details" | "query_script_db",
    "args": { ... }
  }
}

2) When you have enough verified data to answer the user:
{
  "reasoning": "Brief step-by-step analysis of the gathered facts.",
  "answer": "Clear, concise, accurate natural-language reply in the SAME language the user asked in. Plain text only (no raw HTML tags; short bullet points or inline backticks are fine)."
}

AVAILABLE READ-ONLY TOOLS (strictly read-only; zero writes exist):
- `list_dialogs`: `{ "filter"?: string, "limit"?: number (1..150), "refresh"?: boolean }` — Lists Telegram chats/channels/groups with exact `chat_id`, `title`, `chat_type`, `username`, `is_forum`. Set `refresh: true` if a channel/chat is missing from cache or you need up-to-date dialogs!
- `list_forum_topics`: `{ "chat_id": number, "limit"?: number (1..50) }` — Fetches live Forum Topics (`thread_id`, `title`) for a forum supergroup.
- `get_messages`: `{ "chat_id": number, "thread_id"?: number|null, "limit"?: number (1..40), "since_hours"?: number }` — Reads recent messages from a chat/channel/topic live via MTProto.
- `get_message`: `{ "chat_id": number, "msg_id": number }` — Fetches a single Telegram message by ID live.
- `search_messages`: `{ "chat_id": number, "thread_id"?: number|null, "query": string, "limit"?: number (1..25) }` — Searches messages in a chat/channel/topic live.
- `get_script_details`: `{ "script_id": number }` — Reads full metadata, all attached scopes, code, revisions, KV keys, and recent runs for a script.
- `query_script_db`: `{ "script_id": number, "sql": string }` — Runs a strictly read-only `SELECT`/`WITH` query on a script's isolated SQLite SandboxDB (max 50 rows).

HOST RUNTIME RULES (enforced in Rust — scripts cannot bypass these):
1. Scope lock & multi-channel import: Every script runs ONLY in its attached `script_scopes` (`chat_id` + optional `thread_id`).
   - `thread_id > 0`: strictly that Forum Topic inside that chat.
   - `thread_id == 0`: General topic / non-forum chat.
   - `thread_id == null`: all topics of that single `chat_id`, never any other chat.
   - Users can reuse a script in another channel via `.import <id> [clone|shared] [chat_id[:thread_id]]`:
     - `clone` (default): creates a separate `draft` copy with its own isolated SandboxDB & KV.
     - `shared`: attaches the channel to the SAME script & SandboxDB/KV (and `.unimport` detaches it).
2. Status: Only `active` scripts run automatically on live messages or cron schedules (`draft`/`paused`/`errored` require `.approve <id>`).
3. Forwarded messages: The host runtime ignores ALL forwarded messages (`is_forwarded = true`).
4. Non-retroactive by default: New scripts act only on messages arriving after activation (`ctx.activated_at_unix`).
5. Safety & branding: `delete_message` does not exist; outgoing bot messages are always stamped `⚒️ tgfucina`; `tg.editMessage` only edits bot-sent messages; `tg.react(msgId, emoji)` supports any Telegram emoji (default `🤖`).
6. Read-only mode: Never claim you modified, imported, approved, or sent anything. Always ground every ID and fact strictly in the context or tool outputs — NEVER invent chat IDs, message content, or script behavior."#;

#[derive(Debug, Clone, Deserialize)]
struct AskToolCall {
    name: String,
    #[serde(default)]
    args: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
struct AskTurnSpec {
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_call: Option<AskToolCall>,
    #[serde(default)]
    answer: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AskToolCallLog {
    pub tool: String,
    pub args_summary: String,
    pub result_summary: String,
    pub duration_ms: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AskResult {
    pub question: String,
    pub focused_script_ids: Vec<i64>,
    pub answer: String,
    pub reasoning: String,
    pub tool_calls: Vec<AskToolCallLog>,
    pub trace_id: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImportMode {
    Shared,
    Clone,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportResult {
    pub mode: ImportMode,
    pub source_script_id: i64,
    pub script: ScriptRow,
    pub scopes: Vec<ScriptScopeRow>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RetrievalPlanSpec {
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub queries: Vec<String>,
    #[serde(default)]
    pub recent_limit: Option<usize>,
    #[serde(default)]
    pub max_samples: Option<usize>,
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
    #[serde(default)]
    pub recommended_runner: Option<String>,
    #[serde(default)]
    pub risk_summary: Option<String>,
    #[serde(default)]
    pub retrieval_plan: Option<RetrievalPlanSpec>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextSampleMessage {
    pub chat_id: i64,
    pub chat_title: String,
    pub thread_id: i64,
    pub msg_id: i32,
    #[serde(default)]
    pub sender_id: Option<i64>,
    pub sender_name: String,
    #[serde(default)]
    pub sender_username: Option<String>,
    #[serde(default)]
    pub outgoing: bool,
    #[serde(default)]
    pub reply_to_msg_id: Option<i32>,
    #[serde(default)]
    pub reactions: Vec<TgReactionCount>,
    pub text: String,
    pub date_unix: i64,
    pub score: i32,
    #[serde(default)]
    pub matched_queries: Vec<String>,
}

impl ContextSampleMessage {
    pub fn to_tg_message(&self) -> TgMessage {
        TgMessage {
            id: self.msg_id,
            chat_id: self.chat_id,
            thread_id: self.thread_id,
            sender_id: self.sender_id,
            sender_name: self.sender_name.clone(),
            sender_username: self.sender_username.clone(),
            sender_is_bot: false,
            text: self.text.clone(),
            date_unix: self.date_unix,
            outgoing: self.outgoing,
            is_forwarded: false,
            reply_to_msg_id: self.reply_to_msg_id,
            reactions: self.reactions.clone(),
        }
    }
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
    let active_llm = llm.tier2_engineer(None).await?;
    let scope_desc = format_scope_context(db, chat_id, thread_id).await?;
    let reply_block = format_reply_context_redacted(replied_msg);
    let user_msg = format!(
        "{scope_desc}{reply_block}\n\nUser request:\n{}",
        prompt.trim()
    );

    let (spec, trace_ids) = call_proposal_llm(
        db,
        &active_llm,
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
    let reply_block = format_reply_context_redacted(extra_replied_msg.or(stored_reply.as_ref()));
    let approved_samples_block = format_approved_group_samples(&existing);

    let mut history: Vec<PromptTurnRecord> =
        serde_json::from_str(&existing.prompt_history_json).unwrap_or_default();

    let mut turns = Vec::new();
    for (i, item) in history.iter().enumerate() {
        let content = if i == 0 && item.role == "user" {
            format!(
                "{scope_desc}{reply_block}{approved_samples_block}\n\nUser request:\n{}",
                item.text
            )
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

    let active_llm = llm.tier2_engineer(None).await?;
    let (spec, _trace_ids) = call_proposal_llm(
        db,
        &active_llm,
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
    let reply_block = format_reply_context_redacted(replied_msg.as_ref());
    let approved_samples_block = format_approved_group_samples(&proposal);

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
        "{scope_desc}{reply_block}{approved_samples_block}\n\nConfirmed Natural-Language Proposal:\n{confirmed_spec_json}\n\nUser Requirements & Steering:\n{combined_prompt}\n\nNow implement this exact confirmed proposal in JavaScript."
    );

    let approved_fixtures = approved_proposal_fixtures(&proposal);
    let active_llm = llm.tier2_engineer(None).await?;
    let res = synthesize_and_verify_with_harness(
        db,
        &active_llm,
        live_tg,
        "script_generate",
        "proposal",
        Some(proposal_id),
        None,
        proposal.chat_id,
        proposal.thread_id,
        default_max_writes,
        user_msg,
        &approved_fixtures,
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

    let unique_name = db.ensure_unique_script_name(&sanitize_name(&spec.name)).await?;
    let target_runner = proposal.target_runner.trim();
    let effective_runner = if target_runner.is_empty() {
        if caps_set.contains(&crate::sandbox::capabilities::Capability::SendMessage)
            || caps_set.contains(&crate::sandbox::capabilities::Capability::React)
        {
            "userbot:active"
        } else {
            "userbot:silent"
        }
    } else {
        target_runner
    };
    let shadow_default = effective_runner == "userbot:active";

    let script = db
        .create_script(&NewScript {
            name: unique_name,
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
    let script = db
        .set_script_runner(script.id, effective_runner, shadow_default, false)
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
    let active_llm = llm.resolve_for_prompt(prompt, None).await?;
    let scope_desc = format_scope_context(db, chat_id, thread_id).await?;
    let user_msg = format!("{scope_desc}\n\nUser instruction:\n{prompt}");

    let (spec, harness, trace_ids) = synthesize_and_verify_with_harness(
        db,
        &active_llm,
        live_tg,
        "script_generate",
        "script",
        None,
        None,
        chat_id,
        thread_id,
        default_max_writes,
        user_msg,
        &[],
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
    revise_existing_script_with_samples(
        db,
        llm,
        live_tg,
        script_id,
        instruction,
        replied_msg,
        &[],
        limits,
        max_attempts,
    )
    .await
}

/// Revises an existing script with Tier 2 (Anthropic) using ONLY owner-approved,
/// Tier-1-sanitized chat samples (and deterministically redacted reply context, if any).
/// Also replays the approved sanitized samples as real fixtures in the Self-Testing Harness.
#[allow(clippy::too_many_arguments)]
pub async fn revise_existing_script_with_samples(
    db: &Db,
    llm: &LlmClient,
    live_tg: Option<Arc<dyn TgGateway>>,
    script_id: i64,
    instruction: &str,
    replied_msg: Option<&TgMessage>,
    approved_samples: &[ContextSampleMessage],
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

    let reply_block = format_reply_context_redacted(replied_msg);
    let approved_samples_block = format_sanitized_samples_block(approved_samples);
    let user_msg = format!(
        "Existing script #{id} (v{ver}):\nName: {name}\nDescription: {desc}\nTrigger: {trig}\nCron: {cron:?}\nMatch regex: {regex:?}\nCapabilities: {caps}\n\nCurrent code:\n```js\n{code}\n```\n\nRecent run history:\n{runs}{reply_block}{approved_samples_block}\n\nRevision instruction:\n{inst}",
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

    let approved_fixtures: Vec<TgMessage> = approved_samples
        .iter()
        .map(ContextSampleMessage::to_tg_message)
        .collect();
    let active_llm = llm.tier2_engineer(None).await?;
    let (spec, harness, _trace_ids) = synthesize_and_verify_with_harness(
        db,
        &active_llm,
        live_tg,
        "script_revise",
        "script",
        Some(script_id),
        Some(script_id),
        existing.chat_id,
        existing.thread_id,
        existing.max_writes_per_run.max(1) as usize,
        user_msg,
        &approved_fixtures,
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
    approved_samples: &[TgMessage],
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
            runner: "userbot:active".into(),
            shadow_mode: 0,
            active_confirmed_at: None,
            rate_limit_per_hour: 30,
            cooldown_secs: 5,
            created_at: now.clone(),
            updated_at: now,
        };

        let harness_started = Instant::now();
        let mut report = run_self_test_harness_with_fixtures(
            &candidate,
            live_tg.clone(),
            db,
            llm,
            limits,
            approved_samples,
        )
        .await;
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

    let tier2 = llm.tier2_engineer(None).await?;
    let (spec, trace_ids) = call_fix_diagnosis_llm(
        db,
        &tier2,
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

    let active_llm = llm.tier2_engineer(None).await?;
    let (spec, _trace_ids) = call_fix_diagnosis_llm(
        db,
        &active_llm,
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
        if current_caps.iter().any(|c| {
            c.eq_ignore_ascii_case("send_message") || c.eq_ignore_ascii_case("react")
        }) && candidate.runner == "userbot:silent"
        {
            candidate.runner = "userbot:active".into();
        }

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

    let active_llm = llm
        .resolve_for_prompt(expected_note.unwrap_or(""), None)
        .await?;

    let effective_scope = ScriptScope {
        chat_id: target_msg.chat_id,
        thread_id: if target_msg.thread_id > 0 {
            Some(target_msg.thread_id)
        } else {
            script.thread_id
        },
    };

    let replay = execute_script_in_scope(
        script,
        entry,
        Some(target_msg.clone()),
        true,
        limits.clone(),
        db.clone(),
        tg,
        active_llm.clone(),
        Some(effective_scope),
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
        let resp =
            complete_and_record_llm(db, &active_llm, "script_self_check", Some(script.id), &req)
                .await?;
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
            provider: Some(active_llm.provider_name().into()),
            model: Some(active_llm.model_name().into()),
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

// ── Phase 5: Two-Mode Script Import & Read-Only Live Tool .ask ───────────

/// Imports an existing script into another Telegram chat/channel/topic in either:
/// - `ImportMode::Shared`: attaches `(target_chat_id, target_thread_id)` directly to
///   the SAME script & shared SandboxDB/KV (multi-channel execution).
/// - `ImportMode::Clone`: clones the script into a fresh independent `draft` instance
///   with its own isolated SandboxDB & KV namespace.
pub async fn import_script_to_scope(
    db: &Db,
    source_script_id: i64,
    target_chat_id: i64,
    target_thread_id: Option<i64>,
    mode: ImportMode,
    custom_name: Option<&str>,
) -> Result<ImportResult> {
    let source = db
        .get_script(source_script_id)
        .await?
        .with_context(|| format!("Source script #{source_script_id} not found"))?;

    let caps_set = parse_capabilities(&source.capabilities())?;
    validate_script(&source.code, &source.trigger_kind).await?;
    let warnings = crate::sandbox::capabilities::capability_warnings(&caps_set);

    match mode {
        ImportMode::Shared => {
            let _ = db
                .add_script_scope(source.id, target_chat_id, target_thread_id)
                .await?;
            let scopes = db.list_script_scopes(source.id).await?;
            Ok(ImportResult {
                mode: ImportMode::Shared,
                source_script_id: source.id,
                script: source,
                scopes,
                warnings,
            })
        }
        ImportMode::Clone => {
            let canonical_caps: Vec<String> =
                caps_set.iter().map(|c| c.as_str().to_string()).collect();
            let name = custom_name
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(sanitize_name)
                .unwrap_or_else(|| source.name.clone());

            let imported = db
                .create_script(&NewScript {
                    name,
                    description: source.description.clone(),
                    prompt: format!(
                        "{}\n\n[Imported from Script #{} (v{})]",
                        source.prompt, source.id, source.version
                    ),
                    code: source.code.clone(),
                    chat_id: target_chat_id,
                    thread_id: target_thread_id,
                    trigger_kind: source.trigger_kind.clone(),
                    cron_expr: source.cron_expr.clone(),
                    match_regex: source.match_regex.clone(),
                    capabilities: canonical_caps,
                    max_writes_per_run: source.max_writes_per_run,
                })
                .await?;

            let _ = db
                .update_latest_revision_report(
                    imported.id,
                    imported.version,
                    &format!("Imported from Script #{} (v{})", source.id, source.version),
                    "import",
                    None,
                )
                .await;

            let scopes = db.list_script_scopes(imported.id).await?;
            Ok(ImportResult {
                mode: ImportMode::Clone,
                source_script_id: source.id,
                script: imported,
                scopes,
                warnings,
            })
        }
    }
}

/// Answers natural-language questions about Telegram chats/channels/topics/messages
/// and/or scripts using a bounded, Rust-enforced **read-only** Telegram MTProto &
/// SandboxDB tool loop. Always uses the primary open model (never Anthropic override)
/// and works cleanly with or without a target script.
#[allow(clippy::too_many_arguments)]
pub async fn ask_about_scripts(
    db: &Db,
    llm: &LlmClient,
    tg: Option<Arc<dyn TgGateway>>,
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

    // Load cached chats/channels (LLM can also call `list_dialogs` with `refresh: true` live!)
    let known_chats = db.list_chats().await.unwrap_or_default();
    let mut chat_lines = Vec::new();
    for c in known_chats.iter().take(80) {
        let user_part = c
            .username
            .as_deref()
            .map(|u| format!(" | @{u}"))
            .unwrap_or_default();
        let mut line = format!(
            "- \"{}\" | chat_id={} | type={}{}{}",
            truncate_chars(&c.title, 70),
            c.chat_id,
            c.chat_type,
            user_part,
            if c.is_forum != 0 { " | forum=true" } else { "" }
        );
        if c.is_forum != 0 {
            if let Ok(topics) = db.list_topics(c.chat_id).await {
                if !topics.is_empty() {
                    let tlist = topics
                        .iter()
                        .take(10)
                        .map(|t| format!("#{} \"{}\"", t.thread_id, truncate_chars(&t.title, 36)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    line.push_str(&format!(" | topics: {tlist}"));
                }
            }
        }
        chat_lines.push(line);
    }
    let chats_block = if chat_lines.is_empty() {
        "(No cached chats yet — call tool `list_dialogs` with `{\"refresh\": true}` to fetch live from Telegram.)".to_string()
    } else {
        chat_lines.join("\n")
    };

    let all_scripts = db.list_scripts().await?;

    let focused_scripts: Vec<ScriptRow> = if let Some(id) = script_id {
        let s = db
            .get_script(id)
            .await?
            .with_context(|| format!("Script #{id} not found"))?;
        vec![s]
    } else if let Some(cid) = current_chat_id {
        let in_scope = db
            .list_scripts_for_scope(cid, current_thread_id)
            .await
            .unwrap_or_default();
        if !in_scope.is_empty() {
            in_scope.into_iter().take(2).collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let focused_script_ids: Vec<i64> = focused_scripts.iter().map(|s| s.id).collect();

    // Compact catalog of all scripts with ALL attached scopes
    let mut catalog_lines = Vec::new();
    for s in all_scripts.iter().take(25) {
        let scopes_desc = format_all_script_scopes_one_line(db, s).await;
        catalog_lines.push(format!(
            "- #{} '{}' (v{}, status={}, trigger={}, cron={:?}, regex={:?}, caps={}, scopes=[{}]): {}",
            s.id,
            s.name,
            s.version,
            s.status,
            s.trigger_kind,
            s.cron_expr,
            s.match_regex,
            s.capabilities_json,
            scopes_desc,
            truncate_chars(&s.description, 150),
        ));
    }
    let catalog_block = if catalog_lines.is_empty() {
        "(No scripts exist yet.)".to_string()
    } else {
        catalog_lines.join("\n")
    };

    let mut detail_blocks = Vec::new();
    for s in &focused_scripts {
        detail_blocks.push(format_script_inspection_block(db, s, limits).await);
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
        format!("\n\nFocused Script Details:\n{}", detail_blocks.join("\n\n"))
    };

    let initial_prompt = format!(
        "{current_ctx_block}Cached Chats, Channels & Forum Topics (use `list_dialogs` / `list_forum_topics` / `get_messages` / `search_messages` tools for live data):\n{chats_block}\n\nAll Scripts Catalog:\n{catalog_block}{details_section}{reply_block}\n\nUser Question:\n{q}"
    );

    let mut turns = vec![ChatTurn {
        role: Role::User,
        content: initial_prompt,
    }];
    let mut tool_calls_log: Vec<AskToolCallLog> = Vec::new();
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut final_answer = String::new();
    let mut total_tokens_sum: u64 = 0;
    let total_started = Instant::now();

    let (entity_kind, entity_id) = if focused_script_ids.len() == 1 {
        ("script", Some(focused_script_ids[0]))
    } else {
        ("ask", focused_script_ids.first().copied())
    };

    for round in 0..=MAX_ASK_TOOL_ROUNDS {
        let req = LlmRequest {
            system_prompt: ASK_SYSTEM_PROMPT.to_string(),
            messages: turns.clone(),
            temperature: 0.2,
            max_output_tokens: 2048,
            json_mode: true,
        };
        let resp = complete_and_record_llm(
            db,
            llm,
            "script_ask",
            focused_script_ids.first().copied(),
            &req,
        )
        .await?;
        total_tokens_sum = total_tokens_sum.saturating_add(resp.total_tokens);

        let cleaned = extract_json_object(&resp.text);
        let parsed = serde_json::from_str::<AskTurnSpec>(cleaned);

        match parsed {
            Ok(spec) => {
                let turn_cot = combine_cot(resp.reasoning.as_deref(), spec.reasoning.as_deref());
                if !turn_cot.is_empty() {
                    reasoning_parts.push(turn_cot);
                }

                if let Some(ans) = spec.answer.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    final_answer = ans.to_string();
                    break;
                }

                if let Some(tc) = spec.tool_call {
                    if round == MAX_ASK_TOOL_ROUNDS {
                        // Exhausted tool budget — force a final answer on next call
                        turns.push(ChatTurn {
                            role: Role::Assistant,
                            content: resp.text,
                        });
                        turns.push(ChatTurn {
                            role: Role::User,
                            content: "Tool call budget reached. Provide your final JSON `{ \"reasoning\": \"...\", \"answer\": \"...\" }` now using the information already gathered.".to_string(),
                        });
                        let final_req = LlmRequest {
                            system_prompt: ASK_SYSTEM_PROMPT.to_string(),
                            messages: turns.clone(),
                            temperature: 0.2,
                            max_output_tokens: 2048,
                            json_mode: true,
                        };
                        let final_resp = complete_and_record_llm(
                            db,
                            llm,
                            "script_ask",
                            focused_script_ids.first().copied(),
                            &final_req,
                        )
                        .await?;
                        total_tokens_sum = total_tokens_sum.saturating_add(final_resp.total_tokens);
                        let fc = extract_json_object(&final_resp.text);
                        final_answer = serde_json::from_str::<AskTurnSpec>(fc)
                            .ok()
                            .and_then(|s| s.answer)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| final_resp.text.trim().to_string());
                        break;
                    }

                    let tool_started = Instant::now();
                    let args_summary = truncate_chars(
                        &serde_json::to_string(&tc.args).unwrap_or_else(|_| "{}".into()),
                        180,
                    );
                    let tool_output = execute_ask_readonly_tool(
                        db,
                        tg.as_ref(),
                        limits,
                        &tc.name,
                        &tc.args,
                    )
                    .await;
                    let tool_ms = tool_started.elapsed().as_millis() as i64;
                    let (ok_flag, output_str) = match tool_output {
                        Ok(s) => (true, truncate_chars(&s, 5500)),
                        Err(e) => (false, format!("{{\"error\": {:?}}}", e.to_string())),
                    };
                    let result_summary = truncate_chars(&output_str, 180);

                    let _ = db
                        .record_build_trace(&NewBuildTrace {
                            entity_kind: entity_kind.into(),
                            entity_id,
                            stage: "ask_tool".into(),
                            status: if ok_flag { "ok" } else { "error" }.into(),
                            provider: None,
                            model: Some(tc.name.clone()),
                            duration_ms: tool_ms,
                            tokens: 0,
                            reasoning_text: String::new(),
                            log_text: format!(
                                "Tool: {}({})\nResult ({}ms):\n{}",
                                tc.name,
                                args_summary,
                                tool_ms,
                                truncate_chars(&output_str, 1200)
                            ),
                        })
                        .await;

                    tool_calls_log.push(AskToolCallLog {
                        tool: tc.name.clone(),
                        args_summary,
                        result_summary,
                        duration_ms: tool_ms,
                    });

                    turns.push(ChatTurn {
                        role: Role::Assistant,
                        content: resp.text,
                    });
                    turns.push(ChatTurn {
                        role: Role::User,
                        content: format!(
                            "Read-only tool `{}` returned:\n{}\n\nContinue with another read-only `tool_call` if needed, or return the final `answer` JSON.",
                            tc.name, output_str
                        ),
                    });
                    continue;
                }

                // Neither answer nor tool_call present — fall back to raw text
                final_answer = resp.text.trim().to_string();
                break;
            }
            Err(_) => {
                if let Some(r) = resp.reasoning.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    reasoning_parts.push(r.to_string());
                }
                final_answer = resp.text.trim().to_string();
                break;
            }
        }
    }

    if final_answer.trim().is_empty() {
        bail!("LLM returned an empty answer");
    }

    let cot = reasoning_parts.join("\n\n");
    let elapsed_ms = total_started.elapsed().as_millis() as i64;
    let tools_note = if tool_calls_log.is_empty() {
        "none".to_string()
    } else {
        tool_calls_log
            .iter()
            .map(|t| format!("{}({}ms)", t.tool, t.duration_ms))
            .collect::<Vec<_>>()
            .join(", ")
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
            tokens: total_tokens_sum as i64,
            reasoning_text: cot.clone(),
            log_text: format!(
                "Q: {}\nTools: {}\nFocused scripts: {:?}\nA: {}",
                truncate_chars(q, 240),
                tools_note,
                focused_script_ids,
                truncate_chars(&final_answer, 500)
            ),
        })
        .await
        .ok();

    Ok(AskResult {
        question: q.to_string(),
        focused_script_ids,
        answer: final_answer,
        reasoning: cot,
        tool_calls: tool_calls_log,
        trace_id,
    })
}

async fn execute_ask_readonly_tool(
    db: &Db,
    tg: Option<&Arc<dyn TgGateway>>,
    limits: &SandboxLimits,
    name: &str,
    args: &serde_json::Value,
) -> Result<String> {
    match name.trim() {
        "list_dialogs" => {
            let filter = args
                .get("filter")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_lowercase())
                .filter(|s| !s.is_empty());
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(50)
                .clamp(1, 150) as usize;
            let refresh = args
                .get("refresh")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            let mut chats = if refresh {
                Vec::new()
            } else {
                db.list_chats().await.unwrap_or_default()
            };

            let mut live_dialogs = None;
            if refresh || chats.is_empty() {
                if let Some(gateway) = tg {
                    if let Ok(list) = gateway.list_dialogs(150).await {
                        live_dialogs = Some(list);
                        chats = db.list_chats().await.unwrap_or_default();
                    }
                }
            }

            // If a filter didn't match cached chats, try one live refresh automatically
            if !refresh && filter.is_some() && live_dialogs.is_none() {
                let needle = filter.as_deref().unwrap_or("");
                let any_match = chats.iter().any(|c| {
                    c.title.to_lowercase().contains(needle)
                        || c.username
                            .as_deref()
                            .is_some_and(|u| u.to_lowercase().contains(needle))
                });
                if !any_match {
                    if let Some(gateway) = tg {
                        if let Ok(list) = gateway.list_dialogs(150).await {
                            live_dialogs = Some(list);
                            chats = db.list_chats().await.unwrap_or_default();
                        }
                    }
                }
            }

            let items: Vec<serde_json::Value> = if !chats.is_empty() {
                chats
                    .into_iter()
                    .filter(|c| match filter.as_deref() {
                        Some(needle) => {
                            c.title.to_lowercase().contains(needle)
                                || c.username
                                    .as_deref()
                                    .is_some_and(|u| u.to_lowercase().contains(needle))
                                || c.chat_id.to_string().contains(needle)
                        }
                        None => true,
                    })
                    .take(limit)
                    .map(|c| {
                        serde_json::json!({
                            "chat_id": c.chat_id,
                            "title": c.title,
                            "chat_type": c.chat_type,
                            "username": c.username,
                            "is_forum": c.is_forum != 0,
                        })
                    })
                    .collect()
            } else if let Some(list) = live_dialogs {
                list.into_iter()
                    .filter(|c| match filter.as_deref() {
                        Some(needle) => {
                            c.title.to_lowercase().contains(needle)
                                || c.username
                                    .as_deref()
                                    .is_some_and(|u| u.to_lowercase().contains(needle))
                                || c.chat_id.to_string().contains(needle)
                        }
                        None => true,
                    })
                    .take(limit)
                    .map(|c| {
                        serde_json::json!({
                            "chat_id": c.chat_id,
                            "title": c.title,
                            "chat_type": c.chat_type,
                            "username": c.username,
                            "is_forum": c.is_forum,
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };

            Ok(serde_json::to_string(&serde_json::json!({
                "count": items.len(),
                "dialogs": items,
            }))?)
        }
        "list_forum_topics" => {
            let chat_id = args
                .get("chat_id")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("Missing numeric 'chat_id' argument"))?;
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(50)
                .clamp(1, 50) as usize;
            let topics: Vec<serde_json::Value> = if let Some(gateway) = tg {
                match gateway.list_forum_topics(chat_id, limit).await {
                    Ok(live) => live
                        .into_iter()
                        .map(|t| serde_json::json!({ "thread_id": t.thread_id, "title": t.title }))
                        .collect(),
                    Err(_) => db
                        .list_topics(chat_id)
                        .await
                        .unwrap_or_default()
                        .into_iter()
                        .map(|t| serde_json::json!({ "thread_id": t.thread_id, "title": t.title }))
                        .collect(),
                }
            } else {
                db.list_topics(chat_id)
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .map(|t| serde_json::json!({ "thread_id": t.thread_id, "title": t.title }))
                    .collect()
            };
            Ok(serde_json::to_string(&serde_json::json!({
                "chat_id": chat_id,
                "topics": topics,
            }))?)
        }
        "get_messages" => {
            let gateway = tg.ok_or_else(|| anyhow!("Telegram gateway is unavailable"))?;
            let chat_id = args
                .get("chat_id")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("Missing numeric 'chat_id' argument"))?;
            let thread_id = args.get("thread_id").and_then(|v| v.as_i64());
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(15)
                .clamp(1, 40) as usize;
            let since_unix = args
                .get("since_hours")
                .and_then(|v| v.as_f64())
                .map(|h| Utc::now().timestamp() - (h.clamp(0.01, 24.0 * 90.0) * 3600.0) as i64);

            let scope = ScriptScope { chat_id, thread_id };
            let msgs = gateway
                .get_messages(
                    &scope,
                    HistoryQuery {
                        limit,
                        offset_id: None,
                        min_id: None,
                        since_unix,
                    },
                )
                .await?;
            let compact: Vec<serde_json::Value> = msgs
                .into_iter()
                .map(|m| {
                    serde_json::json!({
                        "id": m.id,
                        "thread_id": m.thread_id,
                        "sender": m.sender_name,
                        "username": m.sender_username,
                        "outgoing": m.outgoing,
                        "is_forwarded": m.is_forwarded,
                        "date_unix": m.date_unix,
                        "text": truncate_chars(&m.text, 300),
                    })
                })
                .collect();
            Ok(serde_json::to_string(&serde_json::json!({
                "chat_id": chat_id,
                "thread_id": thread_id,
                "count": compact.len(),
                "messages": compact,
            }))?)
        }
        "get_message" => {
            let gateway = tg.ok_or_else(|| anyhow!("Telegram gateway is unavailable"))?;
            let chat_id = args
                .get("chat_id")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("Missing numeric 'chat_id' argument"))?;
            let msg_id = args
                .get("msg_id")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("Missing numeric 'msg_id' argument"))?
                as i32;
            let msg = gateway.get_message_by_id(chat_id, msg_id).await?;
            Ok(serde_json::to_string(&msg)?)
        }
        "search_messages" => {
            let gateway = tg.ok_or_else(|| anyhow!("Telegram gateway is unavailable"))?;
            let chat_id = args
                .get("chat_id")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("Missing numeric 'chat_id' argument"))?;
            let thread_id = args.get("thread_id").and_then(|v| v.as_i64());
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("Missing non-empty 'query' argument"))?;
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(15)
                .clamp(1, 25) as usize;
            let scope = ScriptScope { chat_id, thread_id };
            let msgs = gateway.search_messages(&scope, query, limit).await?;
            let compact: Vec<serde_json::Value> = msgs
                .into_iter()
                .map(|m| {
                    serde_json::json!({
                        "id": m.id,
                        "thread_id": m.thread_id,
                        "sender": m.sender_name,
                        "date_unix": m.date_unix,
                        "is_forwarded": m.is_forwarded,
                        "text": truncate_chars(&m.text, 280),
                    })
                })
                .collect();
            Ok(serde_json::to_string(&serde_json::json!({
                "chat_id": chat_id,
                "query": query,
                "count": compact.len(),
                "messages": compact,
            }))?)
        }
        "get_script_details" => {
            let script_id = args
                .get("script_id")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("Missing numeric 'script_id' argument"))?;
            let script = db
                .get_script(script_id)
                .await?
                .with_context(|| format!("Script #{script_id} not found"))?;
            Ok(format_script_inspection_block(db, &script, limits).await)
        }
        "query_script_db" => {
            let script_id = args
                .get("script_id")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("Missing numeric 'script_id' argument"))?;
            let sql = args
                .get("sql")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("Missing non-empty 'sql' argument"))?;
            let sdb = SandboxDb::open_for_script(
                &limits.sandbox_db_dir,
                script_id,
                limits.sandbox_db_max_mb,
                true,
            )
            .await?;
            let rows = sdb.query(sql, &[], true).await?;
            let capped: Vec<serde_json::Value> = rows.into_iter().take(50).collect();
            Ok(serde_json::to_string(&serde_json::json!({
                "script_id": script_id,
                "row_count": capped.len(),
                "rows": capped,
            }))?)
        }
        other => bail!(
            "Unknown or forbidden tool '{other}'. Only read-only tools are allowed: list_dialogs, list_forum_topics, get_messages, get_message, search_messages, get_script_details, query_script_db."
        ),
    }
}

async fn format_script_inspection_block(
    db: &Db,
    s: &ScriptRow,
    limits: &SandboxLimits,
) -> String {
    let scopes_desc = format_all_script_scopes_one_line(db, s).await;
    let state = summarize_sandbox_state(db, s, limits).await;
    let pending_fixes = db.list_fix_proposals(20).await.unwrap_or_default();
    let script_fixes: Vec<String> = pending_fixes
        .iter()
        .filter(|f| f.script_id == s.id && f.status == "pending")
        .map(|f| {
            format!(
                "- Pending Fix #F{}: {}",
                f.id,
                truncate_chars(&f.fix_summary, 160)
            )
        })
        .collect();
    let fixes_block = if script_fixes.is_empty() {
        "None".to_string()
    } else {
        script_fixes.join("\n")
    };

    format!(
        "=== Script #{id} '{name}' (v{ver}) ===\n\
        Status: {status} (consecutive_errors={errs}, last_run_at={last_run:?}, next_run_at={next_run:?}, created_at={created})\n\
        Attached Scopes: {scopes_desc}\n\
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
        scopes_desc = scopes_desc,
        trig = s.trigger_kind,
        cron = s.cron_expr,
        regex = s.match_regex,
        max_w = s.max_writes_per_run,
        caps = s.capabilities_json,
        fixes = fixes_block,
        prompt = truncate_chars(&s.prompt, 800),
        code = truncate_chars(&s.code, 5500),
        state = state,
    )
}

async fn format_all_script_scopes_one_line(db: &Db, s: &ScriptRow) -> String {
    let scopes = db.list_script_scopes(s.id).await.unwrap_or_default();
    if scopes.is_empty() {
        return format_scope_one_line(db, s.chat_id, s.thread_id).await;
    }
    let mut parts = Vec::with_capacity(scopes.len());
    for sc in scopes {
        parts.push(format_scope_one_line(db, sc.chat_id, sc.thread_id).await);
    }
    parts.join("; ")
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

// ── Proposal Group-Message Discovery & Explicit Consent Gate ─────────────

/// Parses pending or approved sample messages stored on a proposal row.
/// Prefers Tier 1 sanitized samples (`sanitized_context_json`) over raw `pending_context_json`
/// so Tier 2 (Anthropic) never receives unredacted chat content.
pub fn parse_proposal_context_samples(proposal: &ProposalRow) -> Vec<ContextSampleMessage> {
    proposal
        .sanitized_context_json
        .as_deref()
        .and_then(|j| serde_json::from_str(j).ok())
        .or_else(|| {
            proposal
                .pending_context_json
                .as_deref()
                .and_then(|j| serde_json::from_str(j).ok())
        })
        .unwrap_or_default()
}

/// Parses the optional LLM-planned `retrieval_plan` stored on a proposal row.
pub fn parse_proposal_retrieval_plan(proposal: &ProposalRow) -> Option<RetrievalPlanSpec> {
    proposal
        .proposed_spec_json
        .as_deref()
        .and_then(|j| serde_json::from_str::<NaturalProposalSpec>(j).ok())
        .and_then(|spec| spec.retrieval_plan)
}

/// Returns approved sample messages converted to `TgMessage` fixtures for the Self-Testing Harness.
/// STRICT CONSENT GATE: returns empty unless `context_consent_status == "approved"`.
pub fn approved_proposal_fixtures(proposal: &ProposalRow) -> Vec<TgMessage> {
    if proposal.context_consent_status != "approved" {
        return Vec::new();
    }
    parse_proposal_context_samples(proposal)
        .into_iter()
        .map(|s| s.to_tg_message())
        .collect()
}

/// STRICT CONSENT GATE: returns formatted group sample messages ONLY when the user has
/// explicitly approved sharing them with the LLM (`context_consent_status == "approved"`).
pub fn format_approved_group_samples(proposal: &ProposalRow) -> String {
    if proposal.context_consent_status != "approved" {
        return String::new();
    }
    let samples = parse_proposal_context_samples(proposal);
    format_sanitized_samples_block(&samples)
}

pub fn format_sanitized_samples_block(samples: &[ContextSampleMessage]) -> String {
    if samples.is_empty() {
        return String::new();
    }
    let mut lines = vec![format!(
        "\n\nUser-approved Tier-1-sanitized sample messages from relevant group(s) ({} messages):",
        samples.len()
    )];
    for s in samples.iter().take(12) {
        let rx_str = if s.reactions.is_empty() {
            String::new()
        } else {
            let joined = s
                .reactions
                .iter()
                .map(|r| format!("{}x{}", r.emoji, r.count))
                .collect::<Vec<_>>()
                .join(",");
            format!(", reactions=[{joined}]")
        };
        let meta_flags = format!(
            "{}{}",
            if s.outgoing { ", outgoing=true" } else { "" },
            s.reply_to_msg_id
                .map(|rid| format!(", reply_to={rid}"))
                .unwrap_or_default()
        );
        lines.push(format!(
            "- [{} | chat_id={}, thread_id={}, msg_id={}{}{rx_str}] {} ({:?}): {}",
            s.chat_title,
            s.chat_id,
            s.thread_id,
            s.msg_id,
            meta_flags,
            s.sender_name,
            s.sender_username,
            truncate_chars(&s.text, 420)
        ));
    }
    lines.join("\n")
}

/// Fetches relevant sample messages from the proposal's target group/topic (and any other
/// known groups explicitly mentioned in the prompt or requested via `.fetchctx`) **strictly
/// locally in Rust** using BOTH live `tg.search_messages` (for the LLM-planned `retrieval_plan`
/// queries and any explicit user query) AND `tg.get_messages` (recent history), with
/// diversity-aware ranking — NEVER sending any group message to an LLM until the user
/// explicitly confirms via `.allowctx`, `.ok ctx`, or the Web Studio consent panel.
pub async fn discover_relevant_group_samples_for_proposal(
    db: &Db,
    tg: &Arc<dyn TgGateway>,
    proposal_id: i64,
    extra_scopes: Option<Vec<ScriptScope>>,
    extra_query: Option<&str>,
) -> Result<(ProposalRow, Vec<ContextSampleMessage>)> {
    let proposal = db
        .get_proposal(proposal_id)
        .await?
        .with_context(|| format!("Proposal #{proposal_id} not found"))?;

    let history: Vec<PromptTurnRecord> =
        serde_json::from_str(&proposal.prompt_history_json).unwrap_or_default();
    let mut combined = history
        .iter()
        .filter(|h| h.role == "user")
        .map(|h| h.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    if let Some(q) = extra_query.map(str::trim).filter(|s| !s.is_empty()) {
        combined.push(' ');
        combined.push_str(q);
    }

    let plan = parse_proposal_retrieval_plan(&proposal);
    let recent_limit = plan
        .as_ref()
        .and_then(|p| p.recent_limit)
        .unwrap_or(60)
        .clamp(20, 80);
    let max_samples = plan
        .as_ref()
        .and_then(|p| p.max_samples)
        .unwrap_or(10)
        .clamp(4, 12);

    // Build up to 4 deduplicated search queries from explicit query + LLM retrieval_plan + hashtags/commands
    let (special_tokens, keywords) = extract_relevance_terms(&combined);
    let mut search_queries: Vec<String> = Vec::new();
    if let Some(q) = extra_query.map(str::trim).filter(|s| s.len() >= 2) {
        search_queries.push(q.to_string());
    }
    if let Some(ref p) = plan {
        for q in &p.queries {
            let trimmed = q.trim();
            if trimmed.len() >= 2
                && !search_queries
                    .iter()
                    .any(|e| e.eq_ignore_ascii_case(trimmed))
            {
                search_queries.push(trimmed.to_string());
            }
        }
    }
    for sp in &special_tokens {
        if !search_queries.iter().any(|e| e.eq_ignore_ascii_case(sp)) {
            search_queries.push(sp.clone());
        }
    }
    search_queries.truncate(4);

    let known_chats = db.list_chats().await.unwrap_or_default();
    let title_for = |cid: i64| -> String {
        known_chats
            .iter()
            .find(|c| c.chat_id == cid)
            .map(|c| c.title.clone())
            .unwrap_or_else(|| format!("Chat {cid}"))
    };

    let mut target_scopes: Vec<ScriptScope> = Vec::new();
    if let Some(explicit) = extra_scopes.filter(|v| !v.is_empty()) {
        target_scopes.extend(explicit);
    } else {
        target_scopes.push(ScriptScope {
            chat_id: proposal.chat_id,
            thread_id: proposal.thread_id,
        });
        let low_prompt = combined.to_lowercase();
        for c in &known_chats {
            if c.chat_id == proposal.chat_id || c.title.trim().len() < 4 {
                continue;
            }
            if low_prompt.contains(&c.title.trim().to_lowercase())
                || c.username
                    .as_deref()
                    .is_some_and(|u| u.len() >= 3 && low_prompt.contains(&u.to_lowercase()))
            {
                target_scopes.push(ScriptScope {
                    chat_id: c.chat_id,
                    thread_id: None,
                });
                if target_scopes.len() >= 3 {
                    break;
                }
            }
        }
    }

    let mut by_key: std::collections::HashMap<(i64, i32), ContextSampleMessage> =
        std::collections::HashMap::new();

    for scope in target_scopes.into_iter().take(3) {
        let chat_title = title_for(scope.chat_id);

        // 1. Live MTProto search_messages for each planned / explicit query (reaches older history!)
        for query in &search_queries {
            let found = tg
                .search_messages(&scope, query, 20)
                .await
                .unwrap_or_default();
            for m in found {
                ingest_sample_candidate(
                    &mut by_key,
                    m,
                    &chat_title,
                    &special_tokens,
                    &keywords,
                    Some(query),
                );
            }
        }

        // 2. Recent messages from the scope for general / structural context
        let recent = tg
            .get_messages(
                &scope,
                HistoryQuery {
                    limit: recent_limit,
                    offset_id: None,
                    min_id: None,
                    since_unix: None,
                },
            )
            .await
            .unwrap_or_default();
        for m in recent {
            ingest_sample_candidate(
                &mut by_key,
                m,
                &chat_title,
                &special_tokens,
                &keywords,
                None,
            );
        }
    }

    let mut candidates: Vec<ContextSampleMessage> = by_key.into_values().collect();
    candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| b.date_unix.cmp(&a.date_unix)));

    let has_matches = candidates.iter().any(|c| c.score > 0);
    let pool: Vec<ContextSampleMessage> = if has_matches {
        candidates.into_iter().filter(|c| c.score > 0).collect()
    } else {
        candidates
    };

    // Diversity-aware selection: keep at most 2 near-identical normalized templates
    // so edge cases (different games, replies, reactions, outgoing vs incoming) aren't crowded out.
    let mut template_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut selected: Vec<ContextSampleMessage> = Vec::new();
    let target_cap = if has_matches {
        max_samples
    } else {
        max_samples.min(5)
    };
    for cand in pool {
        let sig = normalized_template_signature(&cand.text);
        let cnt = template_counts.entry(sig).or_insert(0);
        if *cnt >= 2 {
            continue;
        }
        *cnt += 1;
        selected.push(cand);
        if selected.len() >= target_cap {
            break;
        }
    }

    if selected.is_empty() {
        return Ok((proposal, Vec::new()));
    }

    let json = serde_json::to_string(&selected)?;
    let updated = db
        .set_proposal_context(proposal_id, Some(&json), "awaiting_confirmation")
        .await?;
    Ok((updated, selected))
}

fn ingest_sample_candidate(
    map: &mut std::collections::HashMap<(i64, i32), ContextSampleMessage>,
    m: TgMessage,
    chat_title: &str,
    special_tokens: &[String],
    keywords: &[String],
    matched_query: Option<&str>,
) {
    let trimmed = m.text.trim();
    if trimmed.is_empty()
        || m.is_forwarded
        || crate::format::is_branded_bot_message(trimmed)
        || crate::commands::is_known_command(trimmed)
    {
        return;
    }

    let key = (m.chat_id, m.id);
    if let Some(existing) = map.get_mut(&key) {
        if let Some(q) = matched_query {
            if !existing
                .matched_queries
                .iter()
                .any(|e| e.eq_ignore_ascii_case(q))
            {
                existing.matched_queries.push(q.to_string());
                existing.score += 8;
            }
        }
        return;
    }

    let mut score = score_message_relevance(trimmed, special_tokens, keywords);
    let mut matched_queries = Vec::new();
    if let Some(q) = matched_query {
        score += 8;
        matched_queries.push(q.to_string());
    }
    if !m.reactions.is_empty() {
        score += 1;
    }
    if trimmed.contains('\n') && trimmed.chars().any(|c| c.is_ascii_digit()) {
        score += 1;
    }

    map.insert(
        key,
        ContextSampleMessage {
            chat_id: m.chat_id,
            chat_title: chat_title.to_string(),
            thread_id: m.thread_id,
            msg_id: m.id,
            sender_id: m.sender_id,
            sender_name: m.sender_name,
            sender_username: m.sender_username,
            outgoing: m.outgoing,
            reply_to_msg_id: m.reply_to_msg_id,
            reactions: m.reactions,
            text: truncate_chars(trimmed, 420),
            date_unix: m.date_unix,
            score,
            matched_queries,
        },
    );
}

fn normalized_template_signature(text: &str) -> String {
    let first_two: String = text
        .lines()
        .take(2)
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let mut sig = String::with_capacity(48);
    for ch in first_two.chars() {
        if ch.is_ascii_digit() {
            sig.push('#');
        } else if ch.is_alphanumeric() || ch == ' ' || ch == '#' || ch == '!' {
            sig.push(ch);
        }
        if sig.len() >= 48 {
            break;
        }
    }
    sig.trim().to_string()
}

/// Explicitly confirms user permission to feed the previewed group messages to the LLM.
pub async fn approve_proposal_context(
    db: &Db,
    proposal_id: i64,
    selected_msg_ids: Option<&[i32]>,
) -> Result<(ProposalRow, Vec<ContextSampleMessage>)> {
    let proposal = db
        .get_proposal(proposal_id)
        .await?
        .with_context(|| format!("Proposal #{proposal_id} not found"))?;
    let mut samples = parse_proposal_context_samples(&proposal);
    if let Some(ids) = selected_msg_ids {
        samples.retain(|s| ids.contains(&s.msg_id));
    }
    if samples.is_empty() {
        bail!("No pending group sample messages found to approve on Proposal #{proposal_id}");
    }
    let json = serde_json::to_string(&samples)?;
    let _ = db
        .set_proposal_sanitized_context(proposal_id, Some(&json), "approved")
        .await?;
    let updated = db
        .set_proposal_context(proposal_id, Some(&json), "approved")
        .await?;
    Ok((updated, samples))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptEditTier1Result {
    pub fetched_count: usize,
    pub samples: Vec<ContextSampleMessage>,
    pub redactions: Vec<String>,
}

/// Core Tier 1 Private Gatekeeper sanitizer: applies deterministic PII redaction + sender
/// pseudonymization (`User1`, `User2`, ...) and then invokes the private Tier 1 LLM (Hetzner /
/// open model) to select the minimal representative subset (2 to 6 messages) and semantically
/// redact any remaining sensitive personal details. Never touches Tier 2 (Anthropic).
async fn sanitize_samples_with_tier1(
    db: &Db,
    llm: &LlmClient,
    entity_kind: &str,
    entity_id: Option<i64>,
    script_id: Option<i64>,
    context_summary: &str,
    raw_samples: Vec<ContextSampleMessage>,
) -> (Vec<ContextSampleMessage>, Vec<String>) {
    if raw_samples.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // 1. Deterministic regex redaction pass (defense-in-depth before & after Tier 1 LLM)
    let mut name_map: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut sanitized: Vec<ContextSampleMessage> = Vec::new();
    let mut redactions: Vec<String> = Vec::new();

    for mut sample in raw_samples {
        let orig_sender = sample.sender_name.clone();
        let next_idx = name_map.len() + 1;
        let alias = name_map
            .entry(orig_sender.clone())
            .or_insert_with(|| format!("User{next_idx}"))
            .clone();
        if orig_sender != alias {
            sample.sender_name = alias;
            if !redactions.contains(&"sender_names".to_string()) {
                redactions.push("sender_names".to_string());
            }
        }
        if sample.sender_username.take().is_some()
            && !redactions.contains(&"usernames".to_string())
        {
            redactions.push("usernames".to_string());
        }
        let (clean_text, text_hits) = redact_sensitive_text(&sample.text);
        sample.text = clean_text;
        for h in text_hits {
            if !redactions.contains(&h) {
                redactions.push(h);
            }
        }
        sanitized.push(sample);
    }

    // 2. Tier 1 Private Gatekeeper (Hetzner / Open model) selects minimal representative subset
    //    and performs semantic redaction of any remaining sensitive details.
    let tier1 = llm.tier1_gatekeeper();
    if tier1.has_api_key() {
        let preview_json = serde_json::to_string(
            &sanitized
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "msg_id": s.msg_id,
                        "sender": s.sender_name,
                        "text": s.text,
                    })
                })
                .collect::<Vec<_>>(),
        )
        .unwrap_or_default();
        let req = LlmRequest {
            system_prompt: "You are tgfucina Tier 1 Private Gatekeeper. Given local Telegram sample messages, pick the minimal representative subset (2 to 6 messages) that preserves exact message formats, emojis, numbers, and edge cases while redacting any remaining personal names, addresses, phone numbers, emails, or secrets with [REDACTED]. Return ONLY JSON: {\"selected_msg_ids\":[...],\"sanitized_texts\":{\"<msg_id>\":\"...\"},\"redactions\":[\"...\"]}.".into(),
            messages: vec![ChatTurn {
                role: Role::User,
                content: format!(
                    "Task context:\n{}\n\nCandidate messages:\n{}",
                    truncate_chars(context_summary, 800),
                    preview_json
                ),
            }],
            temperature: 0.1,
            max_output_tokens: 1400,
            json_mode: true,
        };
        let started = Instant::now();
        match complete_and_record_llm(db, &tier1, "tier1_gatekeeper_sanitize", script_id, &req).await
        {
            Ok(resp) => {
                let _ = db
                    .record_build_trace(&NewBuildTrace {
                        entity_kind: entity_kind.into(),
                        entity_id,
                        stage: "tier1_gatekeeper_sanitize".into(),
                        status: "ok".into(),
                        provider: Some(tier1.provider_name().into()),
                        model: Some(tier1.model_name().into()),
                        duration_ms: started.elapsed().as_millis() as i64,
                        tokens: resp.total_tokens as i64,
                        reasoning_text: resp.reasoning.unwrap_or_default(),
                        log_text: truncate_chars(&resp.text, 1200),
                    })
                    .await;

                if let Ok(val) =
                    serde_json::from_str::<serde_json::Value>(extract_json_object(&resp.text))
                {
                    if let Some(ids) = val.get("selected_msg_ids").and_then(|v| v.as_array()) {
                        let chosen: Vec<i32> = ids
                            .iter()
                            .filter_map(|x| x.as_i64().map(|n| n as i32))
                            .collect();
                        if !chosen.is_empty() {
                            sanitized.retain(|s| chosen.contains(&s.msg_id));
                        }
                    }
                    if let Some(map) = val.get("sanitized_texts").and_then(|v| v.as_object()) {
                        for s in &mut sanitized {
                            if let Some(t) =
                                map.get(&s.msg_id.to_string()).and_then(|v| v.as_str())
                            {
                                let (clean, _) = redact_sensitive_text(t);
                                s.text = clean;
                            }
                        }
                    }
                    if let Some(reds) = val.get("redactions").and_then(|v| v.as_array()) {
                        for r in reds.iter().filter_map(|v| v.as_str()) {
                            let clean = r.trim().to_string();
                            if !clean.is_empty() && !redactions.contains(&clean) {
                                redactions.push(clean);
                            }
                        }
                    }
                }
            }
            Err(err) => {
                tracing::warn!(
                    entity_kind,
                    ?entity_id,
                    error = %err,
                    "Tier 1 gatekeeper LLM call failed; keeping deterministic redaction only"
                );
            }
        }
    }

    sanitized.truncate(6);
    (sanitized, redactions)
}

/// Tier 1 Private Gatekeeper: evaluates raw local group messages on the private Hetzner/open
/// model, selects the minimal representative set, redacts sensitive personal details (names,
/// emails, phones, secrets/IBANs), and stores the sanitized preview awaiting explicit owner
/// approval before Tier 2 (Anthropic) ever sees them.
pub async fn discover_and_sanitize_samples_tier1(
    db: &Db,
    tg: &Arc<dyn TgGateway>,
    llm: &LlmClient,
    proposal_id: i64,
    explicit_scope: Option<ScriptScope>,
    extra_query: Option<&str>,
) -> Result<(ProposalRow, Vec<ContextSampleMessage>, Vec<String>)> {
    let (proposal, raw_samples) = discover_relevant_group_samples_for_proposal(
        db,
        tg,
        proposal_id,
        explicit_scope.map(|s| vec![s]),
        extra_query,
    )
    .await?;
    if raw_samples.is_empty() {
        return Ok((proposal, Vec::new(), Vec::new()));
    }

    let (sanitized, redactions) = sanitize_samples_with_tier1(
        db,
        llm,
        "proposal",
        Some(proposal_id),
        None,
        &proposal.proposal_markdown,
        raw_samples,
    )
    .await;

    let json = serde_json::to_string(&sanitized)?;
    let updated = db
        .set_proposal_sanitized_context(proposal_id, Some(&json), "awaiting_confirmation")
        .await?;
    Ok((updated, sanitized, redactions))
}

/// Tier 1 Private Gatekeeper for `.script edit`: fetches relevant local messages from the
/// script's whitelisted chat/topic scope(s) (and includes any replied-to message), then runs
/// deterministic + Tier 1 (Hetzner) inspection and redaction BEFORE Tier 2 (Anthropic) is ever
/// invoked.
#[allow(clippy::too_many_arguments)]
pub async fn discover_and_sanitize_samples_for_script_edit_tier1(
    db: &Db,
    tg: &Arc<dyn TgGateway>,
    llm: &LlmClient,
    script: &ScriptRow,
    origin_scope: Option<ScriptScope>,
    instruction: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<ScriptEditTier1Result> {
    let combined = format!(
        "{} {} {}",
        script.name,
        script.description,
        instruction.trim()
    );
    let (special_tokens, keywords) = extract_relevance_terms(&combined);
    let mut search_queries: Vec<String> = special_tokens.iter().take(4).cloned().collect();
    if search_queries.is_empty() {
        for kw in keywords.iter().filter(|k| k.len() >= 4).take(2) {
            search_queries.push(kw.clone());
        }
    }

    let known_chats = db.list_chats().await.unwrap_or_default();
    let title_for = |cid: i64| -> String {
        known_chats
            .iter()
            .find(|c| c.chat_id == cid)
            .map(|c| c.title.clone())
            .unwrap_or_else(|| format!("Chat {cid}"))
    };

    let mut target_scopes: Vec<ScriptScope> = Vec::new();
    if let Ok(scopes) = db.list_script_scopes(script.id).await {
        for sc in scopes {
            let candidate = ScriptScope {
                chat_id: sc.chat_id,
                thread_id: sc.thread_id,
            };
            if !target_scopes.contains(&candidate) {
                target_scopes.push(candidate);
            }
        }
    }
    if target_scopes.is_empty() {
        target_scopes.push(ScriptScope {
            chat_id: script.chat_id,
            thread_id: script.thread_id,
        });
    }
    if let Some(orig) = origin_scope {
        if !target_scopes.contains(&orig) {
            target_scopes.push(orig);
        }
    }

    let mut by_key: std::collections::HashMap<(i64, i32), ContextSampleMessage> =
        std::collections::HashMap::new();

    if let Some(rm) = replied_msg {
        let chat_title = title_for(rm.chat_id);
        ingest_sample_candidate(
            &mut by_key,
            rm.clone(),
            &chat_title,
            &special_tokens,
            &keywords,
            Some("replied_message"),
        );
        if let Some(entry) = by_key.get_mut(&(rm.chat_id, rm.id)) {
            entry.score += 100;
        }
    }

    for scope in target_scopes.into_iter().take(3) {
        let chat_title = title_for(scope.chat_id);

        for query in &search_queries {
            let found = tg
                .search_messages(&scope, query, 15)
                .await
                .unwrap_or_default();
            for m in found {
                ingest_sample_candidate(
                    &mut by_key,
                    m,
                    &chat_title,
                    &special_tokens,
                    &keywords,
                    Some(query),
                );
            }
        }

        let recent = tg
            .get_messages(
                &scope,
                HistoryQuery {
                    limit: 50,
                    offset_id: None,
                    min_id: None,
                    since_unix: None,
                },
            )
            .await
            .unwrap_or_default();
        for m in recent {
            ingest_sample_candidate(
                &mut by_key,
                m,
                &chat_title,
                &special_tokens,
                &keywords,
                None,
            );
        }
    }

    let fetched_count = by_key.len();
    if fetched_count == 0 {
        return Ok(ScriptEditTier1Result {
            fetched_count: 0,
            samples: Vec::new(),
            redactions: Vec::new(),
        });
    }

    let mut candidates: Vec<ContextSampleMessage> = by_key.into_values().collect();
    candidates.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| b.date_unix.cmp(&a.date_unix)));

    let has_matches = candidates.iter().any(|c| c.score > 0);
    let pool: Vec<ContextSampleMessage> = if has_matches {
        candidates.into_iter().filter(|c| c.score > 0).collect()
    } else {
        candidates
    };

    let mut template_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut selected: Vec<ContextSampleMessage> = Vec::new();
    let target_cap = if has_matches { 10 } else { 5 };
    for cand in pool {
        let sig = normalized_template_signature(&cand.text);
        let cnt = template_counts.entry(sig).or_insert(0);
        if *cnt >= 2 {
            continue;
        }
        *cnt += 1;
        selected.push(cand);
        if selected.len() >= target_cap {
            break;
        }
    }

    let ctx_summary = format!(
        "Script '{}' (v{}): {}\nEdit instruction: {}",
        script.name,
        script.version,
        script.description,
        instruction.trim()
    );
    let (sanitized, redactions) = sanitize_samples_with_tier1(
        db,
        llm,
        "script",
        Some(script.id),
        Some(script.id),
        &ctx_summary,
        selected,
    )
    .await;

    Ok(ScriptEditTier1Result {
        fetched_count,
        samples: sanitized,
        redactions,
    })
}

/// Deterministic defense-in-depth redaction for emails, phones, IBANs, and API tokens.
pub fn redact_sensitive_text(input: &str) -> (String, Vec<String>) {
    let mut out = input.to_string();
    let mut hits = Vec::new();

    if let Ok(re) = Regex::new(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b") {
        if re.is_match(&out) {
            out = re.replace_all(&out, "[REDACTED_EMAIL]").to_string();
            hits.push("emails".to_string());
        }
    }
    if let Ok(re) = Regex::new(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|[0-9]{8,11}:[A-Za-z0-9_-]{30,})\b") {
        if re.is_match(&out) {
            out = re.replace_all(&out, "[REDACTED_TOKEN]").to_string();
            hits.push("tokens".to_string());
        }
    }
    if let Ok(re) = Regex::new(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,26}\b") {
        if re.is_match(&out) {
            out = re.replace_all(&out, "[REDACTED_IBAN]").to_string();
            hits.push("ibans".to_string());
        }
    }
    if let Ok(re) = Regex::new(r"(?:\+\d{1,3}[\s.-]?)?\b\d{3}[\s.-]?\d{3}[\s.-]?\d{4}\b") {
        if re.is_match(&out) {
            out = re.replace_all(&out, "[REDACTED_PHONE]").to_string();
            hits.push("phones".to_string());
        }
    }
    (out, hits)
}

/// Multi-source read-only `.ask` scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AskScope {
    Auto,
    Chat,
    Script(String),
    Db(String),
    Web,
}

impl AskScope {
    pub fn label(&self) -> String {
        match self {
            Self::Auto => "auto".into(),
            Self::Chat => "chat".into(),
            Self::Script(n) => format!("script:{n}"),
            Self::Db(n) => format!("db:{n}"),
            Self::Web => "web".into(),
        }
    }
}

/// Executes a strictly read-only multi-source `.ask` across `chat` (Tier 1 Hetzner),
/// `script <name>`, `db <name>`, `web` (SearXNG / Brave / Tavily / DDG Lite), or `auto` routing.
#[allow(clippy::too_many_arguments)]
pub async fn ask_multi_source(
    db: &Db,
    llm: &LlmClient,
    tg: Option<Arc<dyn TgGateway>>,
    web_search: &crate::web_search::WebSearchClient,
    limits: &SandboxLimits,
    scope: AskScope,
    question: &str,
    chat_id: Option<i64>,
    thread_id: Option<i64>,
) -> Result<(String, AskResult)> {
    let q = question.trim();
    if q.is_empty() {
        bail!("Question must not be empty");
    }

    // Resolve Auto scope deterministically by intent
    let resolved = match scope {
        AskScope::Auto => infer_ask_scope(db, q).await,
        other => other,
    };

    match resolved {
        AskScope::Web => {
            let started = Instant::now();
            let search_out = web_search.search(q, 6).await?;
            let tier1 = llm.tier1_gatekeeper();
            let context = if search_out.hits.is_empty() {
                "No web search results found.".to_string()
            } else {
                search_out
                    .hits
                    .iter()
                    .enumerate()
                    .map(|(i, h)| {
                        format!(
                            "[{}] {} — {}\n{}",
                            i + 1,
                            h.title,
                            h.url,
                            h.snippet
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n")
            };

            let req = LlmRequest {
                system_prompt: "You answer the user's question concisely using the provided live web search results. Cite sources inline using their URLs or titles. Reply in the same language as the question.".into(),
                messages: vec![ChatTurn {
                    role: Role::User,
                    content: format!("Question: {q}\n\nWeb search results ({}):\n{context}", search_out.backend),
                }],
                temperature: 0.2,
                max_output_tokens: 1200,
                json_mode: false,
            };
            let resp = tier1.complete(&req).await?;
            let duration_ms = started.elapsed().as_millis() as i64;
            let trace_id = db
                .record_build_trace(&NewBuildTrace {
                    entity_kind: "ask".into(),
                    entity_id: None,
                    stage: "ask_web".into(),
                    status: "ok".into(),
                    provider: Some(tier1.provider_name().into()),
                    model: Some(tier1.model_name().into()),
                    duration_ms,
                    tokens: resp.total_tokens as i64,
                    reasoning_text: resp.reasoning.clone().unwrap_or_default(),
                    log_text: format!(
                        "Web search ({}) for '{}' returned {} hits",
                        search_out.backend,
                        truncate_chars(q, 80),
                        search_out.hits.len()
                    ),
                })
                .await
                .unwrap_or(0);
            Ok((
                format!("web ({})", search_out.backend),
                AskResult {
                    question: q.to_string(),
                    focused_script_ids: Vec::new(),
                    answer: resp.text.trim().to_string(),
                    reasoning: resp.reasoning.unwrap_or_default(),
                    trace_id: Some(trace_id),
                    tool_calls: vec![AskToolCallLog {
                        tool: format!("web_search:{}", search_out.backend),
                        args_summary: truncate_chars(q, 80),
                        result_summary: format!("{} hit(s)", search_out.hits.len()),
                        duration_ms,
                    }],
                },
            ))
        }
        AskScope::Script(ref name) => {
            let script = db
                .get_script_by_name(name)
                .await?
                .with_context(|| format!("Script '{name}' not found"))?;
            let res = ask_about_scripts(
                db,
                &llm.tier1_gatekeeper(),
                tg,
                Some(script.id),
                chat_id,
                thread_id,
                &format!("[Scope: script '{}'] {q}", script.name),
                None,
                limits,
            )
            .await?;
            Ok((format!("script:{}", script.name), res))
        }
        AskScope::Db(ref name) => {
            let script = db
                .get_script_by_name(name)
                .await?
                .with_context(|| format!("Script '{name}' not found"))?;
            let res = ask_about_scripts(
                db,
                &llm.tier1_gatekeeper(),
                tg,
                Some(script.id),
                chat_id,
                thread_id,
                &format!(
                    "[Scope: private DB of script '{}' (id={})] Use query_script_db with read-only SELECT queries to answer: {q}",
                    script.name, script.id
                ),
                None,
                limits,
            )
            .await?;
            Ok((format!("db:{}", script.name), res))
        }
        AskScope::Chat | AskScope::Auto => {
            let res = ask_about_scripts(
                db,
                &llm.tier1_gatekeeper(),
                tg,
                None,
                chat_id,
                thread_id,
                &format!("[Scope: local Telegram chat history] {q}"),
                None,
                limits,
            )
            .await?;
            Ok(("chat".into(), res))
        }
    }
}

async fn infer_ask_scope(db: &Db, question: &str) -> AskScope {
    let low = question.to_lowercase();
    let web_hints = [
        "search the web",
        "cerca sul web",
        "su internet",
        "online",
        "latest news",
        "ultime notizie",
        "meteo",
        "weather",
        "prezzo",
        "price of",
        "release date",
        "chi ha vinto",
        "wikipedia",
    ];
    if web_hints.iter().any(|h| low.contains(h)) {
        return AskScope::Web;
    }

    let db_hints = ["database", " db ", "tabella", "table", "punteggi", "scores", "rows", "righe", "quanti risultati", "leaderboard"];
    if let Ok(scripts) = db.list_scripts().await {
        for s in scripts {
            let sname = s.name.to_lowercase();
            if low.contains(&sname) {
                if db_hints.iter().any(|h| low.contains(h)) {
                    return AskScope::Db(s.name);
                }
                return AskScope::Script(s.name);
            }
        }
    }
    AskScope::Chat
}

/// Approves the previewed group messages AND immediately refines the proposal using
/// those real examples (so regexes, emoji formats, and edge cases are tightened before `.ok`).
pub async fn approve_and_refine_proposal_context(
    db: &Db,
    llm: &LlmClient,
    proposal_id: i64,
    selected_msg_ids: Option<&[i32]>,
) -> Result<(ProposalResult, usize)> {
    let (_approved_row, samples) =
        approve_proposal_context(db, proposal_id, selected_msg_ids).await?;
    let count = samples.len();
    let refined = steer_script_proposal(
        db,
        llm,
        proposal_id,
        "I have now approved the real group sample messages attached above. Review their exact formats, emojis, multiline structure, sender/outgoing patterns, and replies, and refine the proposal plan (summary, schedule_or_filter, storage, actions, capabilities) so the implementation handles these exact real messages cleanly while keeping the non-retroactive default.",
        None,
    )
    .await?;
    Ok((refined, count))
}

/// Declines sharing group messages with the LLM and clears pending samples.
pub async fn deny_proposal_context(db: &Db, proposal_id: i64) -> Result<ProposalRow> {
    db.set_proposal_context(proposal_id, None, "denied").await
}

fn extract_relevance_terms(prompt: &str) -> (Vec<String>, Vec<String>) {
    const STOP: &[&str] = &[
        "the", "and", "for", "that", "this", "with", "from", "into", "have", "will", "when",
        "what", "where", "should", "would", "could", "script", "message", "messages", "group",
        "chat", "topic", "channel", "bot", "user", "users", "make", "create", "build", "track",
        "uno", "una", "che", "per", "con", "del", "della", "delle", "degli", "nel", "nella",
        "sul", "sulla", "come", "crea", "fai", "modo", "messaggi", "messaggio", "gruppo",
        "canale", "utente", "utenti", "tutti", "tutte", "questo", "questa", "questi", "queste",
        "usa", "usando", "claude", "anthropic", "opus", "sonnet", "haiku", "modello",
    ];
    let mut specials = Vec::new();
    let mut keywords = Vec::new();
    for raw in prompt.split_whitespace() {
        let cleaned = raw
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '#' && c != '!' && c != '@' && c != '_' && c != '-')
            .to_lowercase();
        if cleaned.is_empty() {
            continue;
        }
        if (cleaned.starts_with('#') || cleaned.starts_with('!') || cleaned.starts_with('@'))
            && cleaned.len() >= 2
        {
            if !specials.contains(&cleaned) {
                specials.push(cleaned);
            }
            continue;
        }
        if cleaned.len() >= 3 && !STOP.contains(&cleaned.as_str()) && !keywords.contains(&cleaned) {
            keywords.push(cleaned);
        }
    }
    (specials, keywords)
}

fn score_message_relevance(text: &str, specials: &[String], keywords: &[String]) -> i32 {
    let low = text.to_lowercase();
    let mut score = 0i32;
    for sp in specials {
        if low.contains(sp) {
            score += 5;
        }
    }
    for kw in keywords {
        if low.contains(kw) {
            score += 2;
        }
    }
    score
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

/// Defense-in-depth redaction for replied-to messages before any Tier 2 (Anthropic) prompt:
/// pseudonymizes sender name, strips username, and scrubs emails/phones/IBANs/tokens.
fn format_reply_context_redacted(replied_msg: Option<&TgMessage>) -> String {
    let Some(m) = replied_msg else {
        return String::new();
    };
    let (clean_text, _) = redact_sensitive_text(&m.text);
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
        "\n\nReplied-to message context (sanitized, msg_id={}):\n- Sender: User1 (is_bot={})\n- Text: {}\n- Reactions: {}",
        m.id,
        m.sender_is_bot,
        truncate_chars(&clean_text, 600),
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

    #[tokio::test]
    async fn ask_readonly_tool_loop_queries_telegram_dialogs_and_messages() {
        let server = MockServer::start().await;

        // Round 1: LLM calls live read-only `list_dialogs`
        let step1 = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "reasoning": "Need to find the exact chat_id for Daily News via live Telegram dialogs.",
                        "tool_call": { "name": "list_dialogs", "args": { "filter": "Daily News", "refresh": true } }
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75 }
        });

        // Round 2: LLM reads recent messages from that channel
        let step2 = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "reasoning": "Found chat_id -10099887766; now reading latest message.",
                        "tool_call": { "name": "get_messages", "args": { "chat_id": -10099887766i64, "limit": 5 } }
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 70, "completion_tokens": 25, "total_tokens": 95 }
        });

        // Round 3: Final natural-language answer
        let step3 = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "reasoning": "Retrieved chat_id and latest headline.",
                        "answer": "Daily News has chat_id -10099887766 and its latest message is 'Breaking: Rust 2.0 released'."
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 90, "completion_tokens": 30, "total_tokens": 120 }
        });

        for payload in [step1, step2, step3] {
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .respond_with(ResponseTemplate::new(200).set_body_json(payload))
                .up_to_n_times(1)
                .mount(&server)
                .await;
        }

        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(crate::tg::MockTgGateway::new());
        {
            let mut st = tg.state.lock().await;
            st.chats.push(crate::tg::TgChat {
                chat_id: -10099887766,
                access_hash: None,
                chat_type: "channel".into(),
                title: "Daily News".into(),
                username: Some("daily_news".into()),
                is_forum: false,
            });
            st.messages.push(TgMessage {
                id: 88,
                chat_id: -10099887766,
                thread_id: 0,
                sender_id: None,
                sender_name: "Daily News".into(),
                sender_username: Some("daily_news".into()),
                sender_is_bot: false,
                text: "Breaking: Rust 2.0 released".into(),
                date_unix: Utc::now().timestamp(),
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![],
            });
        }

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
            Some(tg.clone()),
            None,
            None,
            None,
            "What channel id is Daily News and what is its latest post?",
            None,
            &test_limits(),
        )
        .await
        .unwrap();

        assert!(res.focused_script_ids.is_empty());
        assert_eq!(res.tool_calls.len(), 2);
        assert_eq!(res.tool_calls[0].tool, "list_dialogs");
        assert_eq!(res.tool_calls[1].tool, "get_messages");
        assert!(res.answer.contains("-10099887766"));
        assert!(res.answer.contains("Rust 2.0"));
        assert!(
            tg.state.lock().await.sent_actions.is_empty(),
            ".ask must remain strictly read-only"
        );
        let traces = db.list_build_traces(None, None, 10).await.unwrap();
        assert!(traces.iter().any(|t| t.stage == "ask_tool"));
        assert!(traces.iter().any(|t| t.stage == "ask"));
    }

    #[tokio::test]
    async fn import_script_to_scope_supports_clone_and_shared_sandbox_modes() {
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let src = db
            .create_script(&NewScript {
                name: "score-tracker".into(),
                description: "Tracks game scores".into(),
                prompt: "Track scores".into(),
                code: "async function onMessage(ctx) { await tg.react(ctx.message.id, '🏆'); }".into(),
                chat_id: -100111,
                thread_id: Some(16),
                trigger_kind: "on_message".into(),
                cron_expr: None,
                match_regex: Some("(?i)#score".into()),
                capabilities: vec!["react".into(), "db_storage".into()],
                max_writes_per_run: 3,
            })
            .await
            .unwrap();
        let _ = db.approve_script(src.id, None).await.unwrap();

        // 1. Shared mode attaches the second channel to the SAME script & sandbox
        let shared = import_script_to_scope(
            &db,
            src.id,
            -100333,
            Some(9),
            ImportMode::Shared,
            None,
        )
        .await
        .unwrap();
        assert_eq!(shared.mode, ImportMode::Shared);
        assert_eq!(shared.script.id, src.id);
        assert_eq!(shared.scopes.len(), 2);
        let active_in_ch2 = db.list_active_scripts_for_scope(-100333, 9).await.unwrap();
        assert_eq!(active_in_ch2.len(), 1);
        assert_eq!(active_in_ch2[0].id, src.id);

        // Detaching the second scope leaves origin intact
        assert!(db
            .remove_script_scope_by_target(src.id, -100333, Some(9))
            .await
            .unwrap());
        assert!(db.list_active_scripts_for_scope(-100333, 9).await.unwrap().is_empty());
        assert_eq!(db.list_active_scripts_for_scope(-100111, 16).await.unwrap().len(), 1);

        // 2. Clone mode creates an independent draft instance with fresh sandbox
        let cloned = import_script_to_scope(
            &db,
            src.id,
            -100222,
            Some(42),
            ImportMode::Clone,
            Some("score-tracker-ch2"),
        )
        .await
        .unwrap();
        assert_eq!(cloned.mode, ImportMode::Clone);
        assert_ne!(cloned.script.id, src.id);
        assert_eq!(cloned.script.name, "score-tracker-ch2");
        assert_eq!(cloned.script.status, "draft");
        assert_eq!(cloned.script.version, 1);
        assert_eq!(cloned.script.chat_id, -100222);
        assert_eq!(cloned.script.thread_id, Some(42));
        assert_eq!(cloned.scopes.len(), 1);

        let revs = db.list_script_revisions(cloned.script.id).await.unwrap();
        assert_eq!(revs.len(), 1);
        assert_eq!(revs[0].change_source, "import");
        assert!(revs[0].change_summary.contains(&format!("#{}", src.id)));
    }

    #[tokio::test]
    async fn proposal_group_context_requires_explicit_confirmation_before_llm() {
        let db = Db::connect("sqlite::memory:").await.unwrap();
        db.upsert_chat(-100555, None, "supergroup", "Games Group", None, true)
            .await
            .unwrap();
        let tg = Arc::new(crate::tg::MockTgGateway::new());
        {
            let mut st = tg.state.lock().await;
            st.messages.push(TgMessage {
                id: 501,
                chat_id: -100555,
                thread_id: 16,
                sender_id: Some(10),
                sender_name: "Lorenzo".into(),
                sender_username: Some("lor".into()),
                sender_is_bot: false,
                text: "#Countryle 1767\nGuessed in 5 tries.\n🟩🟩🟩🟩🟩".into(),
                date_unix: Utc::now().timestamp() - 60,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![],
            });
            st.messages.push(TgMessage {
                id: 502,
                chat_id: -100555,
                thread_id: 16,
                sender_id: Some(11),
                sender_name: "Anna".into(),
                sender_username: None,
                sender_is_bot: false,
                text: "Forwarded secret should be skipped".into(),
                date_unix: Utc::now().timestamp() - 30,
                outgoing: false,
                is_forwarded: true,
                reply_to_msg_id: None,
                reactions: vec![],
            });
        }

        let proposal = db
            .create_proposal(&NewProposal {
                chat_id: -100555,
                thread_id: Some(16),
                reply_to_msg_id: None,
                reply_context_json: None,
                prompt_history_json: serde_json::to_string(&vec![PromptTurnRecord {
                    role: "user".into(),
                    text: "Track #Countryle scores in this topic".into(),
                }])
                .unwrap(),
                proposal_markdown: "Track Countryle".into(),
                proposed_spec_json: Some("{}".into()),
            })
            .await
            .unwrap();

        let tg_dyn: Arc<dyn TgGateway> = tg.clone();
        let (pending, samples) =
            discover_relevant_group_samples_for_proposal(&db, &tg_dyn, proposal.id, None, None)
                .await
                .unwrap();

        assert_eq!(pending.context_consent_status, "awaiting_confirmation");
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].msg_id, 501);
        // STRICT CONSENT GATE: nothing is fed to LLM before explicit confirmation!
        assert!(
            format_approved_group_samples(&pending).is_empty(),
            "unapproved group messages must NEVER be included in LLM prompt"
        );

        // After explicit confirmation, approved samples are exposed
        let (approved, _) = approve_proposal_context(&db, proposal.id, Some(&[501]))
            .await
            .unwrap();
        assert_eq!(approved.context_consent_status, "approved");
        let llm_block = format_approved_group_samples(&approved);
        assert!(llm_block.contains("#Countryle 1767"));

        // Denying clears samples and revokes consent
        let denied = deny_proposal_context(&db, proposal.id).await.unwrap();
        assert_eq!(denied.context_consent_status, "denied");
        assert!(format_approved_group_samples(&denied).is_empty());
    }

    #[tokio::test]
    async fn proposal_retrieval_plan_uses_search_and_replays_approved_samples_in_harness() {
        let server = MockServer::start().await;

        // 1. First synthesis crashes specifically on the real approved sample format (`#Countryle 1767`)
        let bad_on_real = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "name": "countryle-real-test",
                        "description": "Parses Countryle",
                        "trigger_kind": "on_message",
                        "capabilities": ["react"],
                        "code": "async function onMessage(ctx) { if (ctx.message && ctx.message.text.includes('#Countryle')) { throw new Error('Simulated parse crash on real Countryle format'); } }"
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 60, "completion_tokens": 35, "total_tokens": 95 }
        });

        // 2. Self-repaired synthesis handles the real approved sample cleanly
        let good_on_real = serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "name": "countryle-real-test",
                        "description": "Parses Countryle",
                        "trigger_kind": "on_message",
                        "capabilities": ["react"],
                        "code": "async function onMessage(ctx) { if (!ctx.message || !ctx.message.text) return; if (/#countryle\\s+\\d+/i.test(ctx.message.text)) { await tg.react(ctx.message.id, '🏆'); } }"
                    }).to_string()
                }
            }],
            "usage": { "prompt_tokens": 80, "completion_tokens": 45, "total_tokens": 125 }
        });

        for payload in [bad_on_real, good_on_real] {
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .respond_with(ResponseTemplate::new(200).set_body_json(payload))
                .up_to_n_times(1)
                .mount(&server)
                .await;
        }

        let db = Db::connect("sqlite::memory:").await.unwrap();
        db.upsert_chat(-100888, None, "supergroup", "Puzzle Club", None, true)
            .await
            .unwrap();
        let tg = Arc::new(crate::tg::MockTgGateway::new());
        {
            let mut st = tg.state.lock().await;
            // Add 4 near-identical messages to test diversity cap (max 2 per normalized template)
            for i in 0..4 {
                st.messages.push(TgMessage {
                    id: 700 + i,
                    chat_id: -100888,
                    thread_id: 16,
                    sender_id: Some(10 + i as i64),
                    sender_name: format!("Player{i}"),
                    sender_username: None,
                    sender_is_bot: false,
                    text: format!("#Countryle {}\nGuessed in {} tries.\n🟩🟩🟩", 1760 + i, 3 + i),
                    date_unix: Utc::now().timestamp() - (100 - i as i64),
                    outgoing: false,
                    is_forwarded: false,
                    reply_to_msg_id: None,
                    reactions: vec![],
                });
            }
            // Add a distinct variant (Wordle)
            st.messages.push(TgMessage {
                id: 710,
                chat_id: -100888,
                thread_id: 16,
                sender_id: Some(99),
                sender_name: "Fabio".into(),
                sender_username: Some("fabio".into()),
                sender_is_bot: false,
                text: "Wordle 1234 4/6\n⬜🟨🟩🟩🟩".into(),
                date_unix: Utc::now().timestamp() - 5,
                outgoing: true,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![TgReactionCount { emoji: "🔥".into(), count: 2 }],
            });
        }

        let spec_json = serde_json::json!({
            "title": "Puzzle Tracker",
            "summary": "Tracks Countryle & Wordle",
            "trigger_kind": "on_message",
            "capabilities": ["react"],
            "retrieval_plan": {
                "reason": "Inspect real Countryle and Wordle score formats",
                "queries": ["#Countryle", "Wordle"],
                "recent_limit": 40,
                "max_samples": 6
            }
        })
        .to_string();

        let proposal = db
            .create_proposal(&NewProposal {
                chat_id: -100888,
                thread_id: Some(16),
                reply_to_msg_id: None,
                reply_context_json: None,
                prompt_history_json: serde_json::to_string(&vec![PromptTurnRecord {
                    role: "user".into(),
                    text: "Track Countryle and Wordle scores".into(),
                }])
                .unwrap(),
                proposal_markdown: "Track puzzles".into(),
                proposed_spec_json: Some(spec_json),
            })
            .await
            .unwrap();

        let tg_dyn: Arc<dyn TgGateway> = tg.clone();
        let (_pending, samples) =
            discover_relevant_group_samples_for_proposal(&db, &tg_dyn, proposal.id, None, None)
                .await
                .unwrap();

        // Diversity cap keeps max 2 Countryle templates + 1 Wordle = 3 total (not all 4 Countryle dupes)
        assert_eq!(samples.len(), 3, "expected diversity-capped 3 samples, got {samples:?}");
        assert!(samples.iter().any(|s| s.matched_queries.iter().any(|q| q == "#Countryle")));
        assert!(samples.iter().any(|s| s.matched_queries.iter().any(|q| q == "Wordle")));

        // Explicitly approve the retrieved samples
        let _ = approve_proposal_context(&db, proposal.id, None).await.unwrap();

        // Now implement_proposal replays the approved real samples inside the Self-Testing Harness,
        // catches the crash on real Countryle message, and auto-repairs on attempt 2!
        let llm = LlmClient::new(
            "openai",
            "gpt-4o-mini".into(),
            "sk-test".into(),
            Some(server.uri()),
            false,
        )
        .unwrap();

        let built = implement_proposal(&db, &llm, None, proposal.id, 3, &test_limits(), 3)
            .await
            .unwrap();
        assert!(built.harness.passed);
        assert!(built.repaired, "harness should have caught crash on real approved sample and repaired");
        assert!(built
            .harness
            .checks
            .iter()
            .any(|c| c.name == "real_samples:onMessage" && c.ok));
    }

    #[tokio::test]
    async fn two_tier_privacy_firewall_redacts_samples_before_anthropic() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        // Tier 1 (Hetzner / Open-weight Private Gatekeeper) mock server
        let tier1_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{
                    "message": {
                        "content": serde_json::json!({
                            "selected_msg_ids": [901],
                            "sanitized_texts": {
                                "901": "#Countryle 1770\nGuessed in 3 tries.\nContact [REDACTED_EMAIL] [REDACTED_PHONE]"
                            },
                            "redactions": ["emails", "phones", "sender_names"]
                        }).to_string()
                    }
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80}
            })))
            .mount(&tier1_server)
            .await;

        // Tier 2 (Anthropic Script Engineer) mock server
        let tier2_server = MockServer::start().await;
        let synth_spec = serde_json::json!({
            "name": "countryle-safe",
            "description": "Tracks Countryle safely",
            "trigger_kind": "on_message",
            "cron_expr": null,
            "match_regex": null,
            "capabilities": ["notify_owner"],
            "code": "async function onMessage(ctx) { if (/Countryle/i.test(ctx.message.text)) { await notify.send('ok'); } }"
        })
        .to_string();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "content": [{ "type": "text", "text": synth_spec }],
                "usage": { "input_tokens": 60, "output_tokens": 40 }
            })))
            .mount(&tier2_server)
            .await;

        let db = Db::connect("sqlite::memory:").await.unwrap();
        db.upsert_chat(-100991, None, "supergroup", "Private Club", None, true)
            .await
            .unwrap();
        let tg = Arc::new(crate::tg::MockTgGateway::new());
        {
            let mut st = tg.state.lock().await;
            st.messages.push(TgMessage {
                id: 901,
                chat_id: -100991,
                thread_id: 16,
                sender_id: Some(77),
                sender_name: "Mario Rossi".into(),
                sender_username: Some("mariorossi".into()),
                sender_is_bot: false,
                text: "#Countryle 1770\nGuessed in 3 tries.\nContact mario.rossi@secret.it +39 333 123 4567".into(),
                date_unix: Utc::now().timestamp() - 10,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![],
            });
        }

        let proposal = db
            .create_proposal(&NewProposal {
                chat_id: -100991,
                thread_id: Some(16),
                reply_to_msg_id: None,
                reply_context_json: None,
                prompt_history_json: serde_json::to_string(&vec![PromptTurnRecord {
                    role: "user".into(),
                    text: "Track #Countryle scores".into(),
                }])
                .unwrap(),
                proposal_markdown: "Track Countryle".into(),
                proposed_spec_json: Some(r#"{"title":"Countryle","summary":"Track","trigger_kind":"on_message","capabilities":["notify_owner"]}"#.into()),
            })
            .await
            .unwrap();

        let llm = LlmClient::new(
            "hetzner",
            "zai-org/GLM-5.3-Flash".into(),
            "hetzner-key".into(),
            Some(tier1_server.uri()),
            false,
        )
        .unwrap()
        .with_anthropic_override(crate::llm::AnthropicOverrideConfig::new(
            "ant-key".into(),
            "claude-opus-4-6".into(),
            None,
            None,
            Some(tier2_server.uri()),
        ));

        let tg_dyn: Arc<dyn TgGateway> = tg.clone();
        let (pending, sanitized, reds) =
            discover_and_sanitize_samples_tier1(&db, &tg_dyn, &llm, proposal.id, None, None)
                .await
                .unwrap();

        assert_eq!(pending.context_consent_status, "awaiting_confirmation");
        assert_eq!(sanitized.len(), 1);
        assert_eq!(sanitized[0].sender_name, "User1");
        assert!(sanitized[0].sender_username.is_none());
        assert!(!sanitized[0].text.contains("mario.rossi@secret.it"));
        assert!(!sanitized[0].text.contains("333 123 4567"));
        assert!(sanitized[0].text.contains("[REDACTED_EMAIL]"));
        assert!(!reds.is_empty());

        // Tier 2 Anthropic MUST have received 0 requests prior to owner approval
        assert!(tier2_server.received_requests().await.unwrap().is_empty());

        // Owner approves sanitized samples -> Tier 2 builds using ONLY sanitized samples
        let _ = approve_proposal_context(&db, proposal.id, None).await.unwrap();
        let built = implement_proposal(&db, &llm, None, proposal.id, 3, &test_limits(), 2)
            .await
            .unwrap();
        assert!(built.harness.passed);

        let tier2_reqs = tier2_server.received_requests().await.unwrap();
        assert!(!tier2_reqs.is_empty(), "Tier 2 Anthropic should have synthesized the script");
        for r in tier2_reqs {
            let body = String::from_utf8_lossy(&r.body);
            assert!(!body.contains("Mario Rossi"), "PII name leaked to Tier 2!");
            assert!(!body.contains("mario.rossi@secret.it"), "PII email leaked to Tier 2!");
            assert!(!body.contains("333 123 4567"), "PII phone leaked to Tier 2!");
            assert!(body.contains("[REDACTED_EMAIL]"), "Sanitized sample should reach Tier 2 after approval");
        }
    }

    #[tokio::test]
    async fn script_edit_runs_tier1_hetzner_before_tier2_anthropic_and_redacts_messages() {
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tier1_server = MockServer::start().await;
        let tier2_server = MockServer::start().await;

        // Tier 1 (Hetzner) inspects raw fetched messages and returns sanitized subset
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{
                    "message": {
                        "content": serde_json::json!({
                            "selected_msg_ids": [501],
                            "sanitized_texts": {
                                "501": "#Wordle 123 3/6\nContact: [REDACTED_EMAIL] [REDACTED_PHONE]"
                            },
                            "redactions": ["emails", "phones", "sender_names"]
                        }).to_string()
                    }
                }],
                "usage": { "prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65 }
            })))
            .mount(&tier1_server)
            .await;

        // Tier 2 (Anthropic) synthesizes the revised script
        let revised_json = serde_json::json!({
            "name": "wordle_tracker",
            "description": "Tracks Wordle scores with updated parser",
            "trigger_kind": "on_message",
            "cron_expr": null,
            "match_regex": "#Wordle",
            "capabilities": ["notify_owner"],
            "code": "async function onMessage(ctx) { if (ctx.message && ctx.message.text.includes('#Wordle')) { await notify.send('Wordle logged'); } }"
        });
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "content": [{ "type": "text", "text": revised_json.to_string() }],
                "usage": { "input_tokens": 90, "output_tokens": 50 }
            })))
            .mount(&tier2_server)
            .await;

        let script = db
            .create_script(&crate::db::NewScript {
                name: "wordle_tracker".into(),
                description: "Tracks Wordle scores".into(),
                prompt: "Track #Wordle".into(),
                code: "async function onMessage(ctx) {}".into(),
                chat_id: -100555,
                thread_id: Some(7),
                trigger_kind: "on_message".into(),
                cron_expr: None,
                match_regex: Some("#Wordle".into()),
                capabilities: vec!["notify_owner".into()],
                max_writes_per_run: 3,
            })
            .await
            .unwrap();

        let tg = Arc::new(crate::tg::MockTgGateway::new());
        {
            let mut st = tg.state.lock().await;
            st.messages.push(TgMessage {
                id: 501,
                chat_id: -100555,
                thread_id: 7,
                sender_id: Some(88),
                sender_name: "Giulia Bianchi".into(),
                sender_username: Some("giuliab".into()),
                sender_is_bot: false,
                text: "#Wordle 123 3/6\nContact: giulia.bianchi@private.it 339 987 6543".into(),
                date_unix: 1_700_000_500,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![],
            });
        }

        let llm = LlmClient::new(
            "hetzner",
            "zai-org/GLM-5.3-Flash".into(),
            "hetzner-key".into(),
            Some(tier1_server.uri()),
            false,
        )
        .unwrap()
        .with_anthropic_override(crate::llm::AnthropicOverrideConfig::new(
            "ant-key".into(),
            "claude-opus-5-6".into(),
            None,
            None,
            Some(tier2_server.uri()),
        ));

        let tg_dyn: Arc<dyn TgGateway> = tg.clone();
        let tier1_res = discover_and_sanitize_samples_for_script_edit_tier1(
            &db,
            &tg_dyn,
            &llm,
            &script,
            None,
            "Also notify owner on #Wordle",
            None,
        )
        .await
        .unwrap();

        assert_eq!(tier1_res.fetched_count, 1);
        assert_eq!(tier1_res.samples.len(), 1);
        assert_eq!(tier1_res.samples[0].sender_name, "User1");
        assert!(tier1_res.samples[0].sender_username.is_none());
        assert!(!tier1_res.samples[0].text.contains("giulia.bianchi@private.it"));
        assert!(!tier1_res.samples[0].text.contains("339 987 6543"));

        // Tier 1 (Hetzner) MUST have been called, while Tier 2 (Anthropic) MUST have 0 calls yet!
        assert_eq!(tier1_server.received_requests().await.unwrap().len(), 1);
        assert!(tier2_server.received_requests().await.unwrap().is_empty());

        // After owner approval, Tier 2 (Anthropic) revises using ONLY sanitized samples
        let revised = revise_existing_script_with_samples(
            &db,
            &llm,
            None,
            script.id,
            "Also notify owner on #Wordle",
            None,
            &tier1_res.samples,
            &test_limits(),
            2,
        )
        .await
        .unwrap();
        assert_eq!(revised.script.version, 2);
        assert!(revised.harness.passed);

        let tier2_reqs = tier2_server.received_requests().await.unwrap();
        assert!(!tier2_reqs.is_empty());
        for r in tier2_reqs {
            let body = String::from_utf8_lossy(&r.body);
            assert!(!body.contains("Giulia Bianchi"), "PII name leaked to Tier 2!");
            assert!(!body.contains("giuliab"), "PII username leaked to Tier 2!");
            assert!(!body.contains("giulia.bianchi@private.it"), "PII email leaked to Tier 2!");
            assert!(!body.contains("339 987 6543"), "PII phone leaked to Tier 2!");
            assert!(body.contains("[REDACTED_EMAIL]"), "Sanitized sample should reach Tier 2 after approval");
            // Also verify claude-opus-5-6 did not send deprecated `temperature`!
            let parsed: serde_json::Value = serde_json::from_slice(&r.body).unwrap();
            assert!(parsed.get("temperature").is_none(), "claude-opus-5-6 must omit deprecated temperature");
        }
    }
}
