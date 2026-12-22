pub mod capabilities;
pub mod db;

use crate::control_bot::{ControlBot, ControlTopic, OriginRef};
use crate::db::{Db, NewLlmUsage, ScriptRow};
use crate::format::{escape_html, truncate_chars, DEFAULT_REACTION_EMOJI};
use crate::llm::{ChatTurn, LlmClient, LlmRequest, Role};
use crate::sandbox::capabilities::{parse_capabilities, Capability};
use crate::sandbox::db::SandboxDb;
use crate::tg::{
    HistoryQuery, InlineButton, InlineKeyboard, ScriptScope, SendOpts, TgGateway, TgMessage,
};
use crate::worker_pool::WorkerBotGateway;
use anyhow::{anyhow, bail, Result};
use chrono::Utc;
use rquickjs::function::Async;
use rquickjs::{AsyncContext, AsyncRuntime, CatchResultExt, CaughtError, Function, Promise, Value};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, OnceCell};

const MAX_LOG_BYTES: usize = 32 * 1024;
const MAX_STACK_BYTES: usize = 512 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryPoint {
    OnMessage,
    OnSchedule,
    Run,
    OnCallback,
}

impl EntryPoint {
    pub fn js_name(&self) -> &'static str {
        match self {
            Self::OnMessage => "onMessage",
            Self::OnSchedule => "onSchedule",
            Self::Run => "run",
            Self::OnCallback => "onCallback",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallbackContextPayload {
    pub id: String,
    pub data: String,
    pub user_id: i64,
    pub user_name: String,
    pub username: Option<String>,
    pub msg_id: Option<i32>,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
}

#[derive(Clone, Default)]
pub struct SandboxRuntimeExtras {
    pub control_bot: Option<Arc<ControlBot>>,
    pub worker_gateway: Option<Arc<WorkerBotGateway>>,
    pub shadow_mode_override: Option<bool>,
    pub callback: Option<CallbackContextPayload>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordedAction {
    pub action: String,
    pub simulated: bool,
    pub summary: String,
    pub details: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionResult {
    pub ok: bool,
    pub dry_run: bool,
    pub duration_ms: i64,
    pub logs: String,
    pub actions: Vec<RecordedAction>,
    pub llm_calls: i64,
    pub llm_tokens: i64,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SandboxLimits {
    pub memory_limit_bytes: usize,
    pub timeout: Duration,
    pub max_writes: usize,
    pub daily_llm_call_limit: i64,
    pub sandbox_db_dir: PathBuf,
    pub sandbox_db_max_mb: usize,
}

struct SharedRunState {
    script_id: i64,
    script_name: String,
    runner: String,
    shadow_mode: bool,
    scope: ScriptScope,
    capabilities: BTreeSet<Capability>,
    dry_run: bool,
    max_writes: usize,
    daily_llm_call_limit: i64,
    sandbox_db_dir: PathBuf,
    sandbox_db_max_mb: usize,
    sandbox_db: OnceCell<SandboxDb>,
    writes_used: AtomicUsize,
    llm_calls: AtomicI64,
    llm_tokens: AtomicI64,
    logs: Mutex<String>,
    actions: Mutex<Vec<RecordedAction>>,
    db: Db,
    tg: Arc<dyn TgGateway>,
    llm: LlmClient,
    control_bot: Option<Arc<ControlBot>>,
    worker_gateway: Option<Arc<WorkerBotGateway>>,
}

impl SharedRunState {
    async fn get_sandbox_db(&self) -> Result<&SandboxDb> {
        self.sandbox_db
            .get_or_try_init(|| async {
                SandboxDb::open_for_script(
                    &self.sandbox_db_dir,
                    self.script_id,
                    self.sandbox_db_max_mb,
                    self.dry_run,
                )
                .await
            })
            .await
    }
    async fn append_log(&self, level: &str, msg: &str) {
        let mut guard = self.logs.lock().await;
        if guard.len() >= MAX_LOG_BYTES {
            return;
        }
        let line = format!("[{level}] {msg}\n");
        let remaining = MAX_LOG_BYTES.saturating_sub(guard.len());
        if line.len() <= remaining {
            guard.push_str(&line);
        } else {
            let truncated = truncate_chars(&line, remaining.saturating_sub(16));
            guard.push_str(&truncated);
            guard.push_str("\n[truncated]\n");
        }
    }

    async fn push_action(&self, action: RecordedAction) {
        self.actions.lock().await.push(action);
    }

    fn require_cap(&self, cap: Capability) -> Result<()> {
        if !self.capabilities.contains(&cap) {
            bail!(
                "PermissionDenied: script #{} lacks '{}' capability",
                self.script_id,
                cap.as_str()
            );
        }
        Ok(())
    }

    fn ensure_not_silent_runner(&self, action: &str) -> Result<()> {
        if self.runner == "userbot:silent" {
            bail!(
                "PermissionDenied: script #{} runs as 'userbot:silent' and is strictly blocked from '{action}' in chats (use notify.send() for private Control Bot alerts)",
                self.script_id
            );
        }
        Ok(())
    }

    fn consume_write_slot(&self) -> Result<()> {
        let prev = self.writes_used.fetch_add(1, Ordering::SeqCst);
        if prev >= self.max_writes {
            bail!(
                "WriteQuotaExceeded: script #{} exceeded max {} Telegram write(s) per run",
                self.script_id,
                self.max_writes
            );
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct HostResponse {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn host_ok(data: serde_json::Value) -> String {
    serde_json::to_string(&HostResponse {
        ok: true,
        data: Some(data),
        error: None,
    })
    .unwrap_or_else(|_| r#"{"ok":true,"data":null}"#.to_string())
}

fn host_err(msg: impl ToString) -> String {
    serde_json::to_string(&HostResponse {
        ok: false,
        data: None,
        error: Some(msg.to_string()),
    })
    .unwrap_or_else(|_| r#"{"ok":false,"error":"serialization_error"}"#.to_string())
}

const HOST_SHIM_JS: &str = r#"
function __unwrap(raw) {
  const res = JSON.parse(raw);
  if (!res.ok) {
    throw new Error(res.error || "Host call failed");
  }
  return res.data;
}

globalThis.tg = Object.freeze({
  getMessages: async (opts) => __unwrap(await __host_tg_get_messages(JSON.stringify(opts || {}))),
  getMessage: async (msgId) => __unwrap(await __host_tg_get_message(Number(msgId))),
  searchMessages: async (query, limit) => __unwrap(await __host_tg_search_messages(String(query || ""), Number(limit || 50))),
  sendMessage: async (text, opts) => __unwrap(await __host_tg_send_message(String(text ?? ""), JSON.stringify(opts || {}))),
  editMessage: async (msgId, text, opts) => __unwrap(await __host_tg_edit_message(Number(msgId), String(text ?? ""), JSON.stringify(opts || {}))),
  react: async (msgId, emoji) => __unwrap(await __host_tg_react(Number(msgId), emoji === undefined || emoji === null ? "" : String(emoji))),
});

globalThis.kv = Object.freeze({
  get: async (key) => __unwrap(await __host_kv_get(String(key))),
  set: async (key, value) => __unwrap(await __host_kv_set(String(key), JSON.stringify(value ?? null))),
  delete: async (key) => __unwrap(await __host_kv_delete(String(key))),
  list: async (prefix) => __unwrap(await __host_kv_list(String(prefix || ""))),
  incr: async (key, delta) => __unwrap(await __host_kv_incr(String(key), Number(delta === undefined ? 1 : delta))),
});

globalThis.db = Object.freeze({
  exec: async (sql, params) => __unwrap(await __host_db_exec(String(sql ?? ""), JSON.stringify(Array.isArray(params) ? params : []))),
  query: async (sql, params) => __unwrap(await __host_db_query(String(sql ?? ""), JSON.stringify(Array.isArray(params) ? params : []))),
  queryOne: async (sql, params) => __unwrap(await __host_db_query_one(String(sql ?? ""), JSON.stringify(Array.isArray(params) ? params : []))),
});

globalThis.llm = Object.freeze({
  complete: async (prompt, opts) => __unwrap(await __host_llm_complete(String(prompt ?? ""), JSON.stringify(opts || {}))),
});

globalThis.notify = Object.freeze({
  send: async (text) => __unwrap(await __host_notify_send(String(text ?? ""))),
});

globalThis.log = Object.freeze({
  info: (...args) => { __host_log("info", args.map(a => typeof a === "string" ? a : JSON.stringify(a)).join(" ")); },
  warn: (...args) => { __host_log("warn", args.map(a => typeof a === "string" ? a : JSON.stringify(a)).join(" ")); },
  error: (...args) => { __host_log("error", args.map(a => typeof a === "string" ? a : JSON.stringify(a)).join(" ")); },
});

globalThis.console = Object.freeze({
  log: (...args) => globalThis.log.info(...args),
  info: (...args) => globalThis.log.info(...args),
  warn: (...args) => globalThis.log.warn(...args),
  error: (...args) => globalThis.log.error(...args),
});

globalThis.escapeHtml = (s) => String(s ?? "")
  .replace(/&/g, "&amp;")
  .replace(/</g, "&lt;")
  .replace(/>/g, "&gt;");
"#;

/// Validates JS syntax and checks that the required entry point function(s) exist
/// in a zero-capability throwaway QuickJS runtime.
pub async fn validate_script(code: &str, trigger_kind: &str) -> Result<()> {
    let required: Vec<&str> = match trigger_kind {
        "on_message" => vec!["onMessage"],
        "cron" => vec!["onSchedule"],
        "one_shot" => vec!["run"],
        "hybrid" => vec!["onMessage", "onSchedule"],
        other => bail!("Unsupported trigger_kind '{other}' (expected on_message, cron, one_shot, hybrid)"),
    };

    let rt = AsyncRuntime::new().map_err(|e| anyhow!("Failed to create QuickJS runtime: {e}"))?;
    rt.set_memory_limit(8 * 1024 * 1024).await;
    rt.set_max_stack_size(MAX_STACK_BYTES).await;
    let deadline = Instant::now() + Duration::from_secs(2);
    rt.set_interrupt_handler(Some(Box::new(move || Instant::now() >= deadline)))
        .await;

    let ctx = AsyncContext::full(&rt)
        .await
        .map_err(|e| anyhow!("Failed to create QuickJS context: {e}"))?;

    let code_owned = code.to_string();
    let check_res: Result<()> = ctx
        .async_with(async move |ctx| -> Result<()> {
            ctx.eval::<(), _>(code_owned.as_str())
                .catch(&ctx)
                .map_err(|e| anyhow!("JavaScript syntax/load error: {}", format_caught(e)))?;

            let globals = ctx.globals();
            for name in &required {
                let val: Value = globals
                    .get(*name)
                    .map_err(|e| anyhow!("Failed inspecting global '{name}': {e}"))?;
                if !val.is_function() {
                    bail!("Script with trigger_kind='{trigger_kind}' must define `async function {name}(ctx)`");
                }
            }
            Ok(())
        })
        .await
        .map_err(|e| anyhow!("QuickJS validation runtime error: {e}"))?;

    check_res
}

#[derive(Debug, Clone, Serialize)]
pub struct ScriptContextPayload {
    pub script_id: i64,
    pub script_name: String,
    pub runner: String,
    pub shadow_mode: bool,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub dry_run: bool,
    pub now_iso: String,
    pub now_unix: i64,
    pub activated_at_unix: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<TgMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callback: Option<CallbackContextPayload>,
}

/// Executes a script in a fresh, isolated QuickJS runtime locked to the script's
/// primary `(chat_id, thread_id)` scope.
#[allow(clippy::too_many_arguments)]
pub async fn execute_script(
    script: &ScriptRow,
    entry: EntryPoint,
    incoming_message: Option<TgMessage>,
    dry_run: bool,
    limits: SandboxLimits,
    db: Db,
    tg: Arc<dyn TgGateway>,
    llm: LlmClient,
) -> ExecutionResult {
    execute_script_in_scope(
        script,
        entry,
        incoming_message,
        dry_run,
        limits,
        db,
        tg,
        llm,
        None,
    )
    .await
}

/// Executes a script in a fresh, isolated QuickJS runtime with strict resource,
/// capability, scope, write-budget, and LLM-budget enforcement. When `scope_override`
/// is provided (e.g., for a shared-sandbox script attached to multiple chats/topics),
/// `ctx.chat_id`/`ctx.thread_id` and all `tg.*` calls lock to that approved scope while
/// `db.*` and `kv.*` remain bound to `script.id`.
#[allow(clippy::too_many_arguments)]
pub async fn execute_script_in_scope(
    script: &ScriptRow,
    entry: EntryPoint,
    incoming_message: Option<TgMessage>,
    dry_run: bool,
    limits: SandboxLimits,
    db: Db,
    tg: Arc<dyn TgGateway>,
    llm: LlmClient,
    scope_override: Option<ScriptScope>,
) -> ExecutionResult {
    execute_script_v2(
        script,
        entry,
        incoming_message,
        dry_run,
        limits,
        db,
        tg,
        llm,
        scope_override,
        SandboxRuntimeExtras::default(),
    )
    .await
}

/// Full v2 sandbox execution supporting runner guardrails (`userbot:silent`, `userbot:active`, `bot:<alias>`),
/// shadow mode output diversion to Control Bot, `notify.send()`, inline buttons, and `onCallback`.
#[allow(clippy::too_many_arguments)]
pub async fn execute_script_v2(
    script: &ScriptRow,
    entry: EntryPoint,
    incoming_message: Option<TgMessage>,
    dry_run: bool,
    limits: SandboxLimits,
    db: Db,
    tg: Arc<dyn TgGateway>,
    llm: LlmClient,
    scope_override: Option<ScriptScope>,
    extras: SandboxRuntimeExtras,
) -> ExecutionResult {
    let started = Instant::now();
    let caps = match parse_capabilities(&script.capabilities()) {
        Ok(c) => c,
        Err(err) => {
            return ExecutionResult {
                ok: false,
                dry_run,
                duration_ms: started.elapsed().as_millis() as i64,
                logs: String::new(),
                actions: Vec::new(),
                llm_calls: 0,
                llm_tokens: 0,
                error: Some(err.to_string()),
            };
        }
    };

    let scope = scope_override.unwrap_or(ScriptScope {
        chat_id: script.chat_id,
        thread_id: script.thread_id,
    });
    let effective_chat_id = scope.chat_id;
    let effective_thread_id = scope.thread_id;
    let shadow_mode = extras
        .shadow_mode_override
        .unwrap_or_else(|| script.is_shadow());

    let shared = Arc::new(SharedRunState {
        script_id: script.id,
        script_name: script.name.clone(),
        runner: script.runner.clone(),
        shadow_mode,
        scope,
        capabilities: caps,
        dry_run,
        max_writes: (script.max_writes_per_run.max(1) as usize).min(limits.max_writes),
        daily_llm_call_limit: limits.daily_llm_call_limit,
        sandbox_db_dir: limits.sandbox_db_dir,
        sandbox_db_max_mb: limits.sandbox_db_max_mb,
        sandbox_db: OnceCell::new(),
        writes_used: AtomicUsize::new(0),
        llm_calls: AtomicI64::new(0),
        llm_tokens: AtomicI64::new(0),
        logs: Mutex::new(String::new()),
        actions: Mutex::new(Vec::new()),
        db,
        tg,
        llm,
        control_bot: extras.control_bot,
        worker_gateway: extras.worker_gateway,
    });

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_for_irq = cancel_flag.clone();
    let deadline = Instant::now() + limits.timeout;

    let rt = match AsyncRuntime::new() {
        Ok(r) => r,
        Err(err) => {
            return ExecutionResult {
                ok: false,
                dry_run,
                duration_ms: started.elapsed().as_millis() as i64,
                logs: String::new(),
                actions: Vec::new(),
                llm_calls: 0,
                llm_tokens: 0,
                error: Some(format!("Failed to initialize QuickJS runtime: {err}")),
            };
        }
    };

    rt.set_memory_limit(limits.memory_limit_bytes).await;
    rt.set_max_stack_size(MAX_STACK_BYTES).await;
    rt.set_interrupt_handler(Some(Box::new(move || {
        Instant::now() >= deadline || cancel_for_irq.load(Ordering::Relaxed)
    })))
    .await;

    let ctx = match AsyncContext::full(&rt).await {
        Ok(c) => c,
        Err(err) => {
            return ExecutionResult {
                ok: false,
                dry_run,
                duration_ms: started.elapsed().as_millis() as i64,
                logs: String::new(),
                actions: Vec::new(),
                llm_calls: 0,
                llm_tokens: 0,
                error: Some(format!("Failed to initialize QuickJS context: {err}")),
            };
        }
    };

    let now = Utc::now();
    let activated_at_unix = chrono::DateTime::parse_from_rfc3339(&script.created_at)
        .map(|dt| dt.timestamp())
        .unwrap_or_else(|_| now.timestamp());
    let ctx_payload = ScriptContextPayload {
        script_id: script.id,
        script_name: script.name.clone(),
        runner: script.runner.clone(),
        shadow_mode,
        chat_id: effective_chat_id,
        thread_id: effective_thread_id,
        dry_run,
        now_iso: now.to_rfc3339(),
        now_unix: now.timestamp(),
        activated_at_unix,
        message: incoming_message,
        callback: extras.callback,
    };
    let ctx_json = serde_json::to_string(&ctx_payload).unwrap_or_else(|_| "{}".to_string());
    let code = script.code.clone();
    let entry_name = entry.js_name().to_string();
    let shared_for_js = shared.clone();

    let run_fut = ctx.async_with(async move |ctx| -> Result<()> {
        register_host_functions(&ctx, shared_for_js)?;

        ctx.eval::<(), _>(HOST_SHIM_JS)
            .catch(&ctx)
            .map_err(|e| anyhow!("Host shim error: {}", format_caught(e)))?;

        ctx.eval::<(), _>(code.as_str())
            .catch(&ctx)
            .map_err(|e| anyhow!("Script load error: {}", format_caught(e)))?;

        let globals = ctx.globals();
        globals
            .set("__tgfucina_ctx_json", ctx_json)
            .map_err(|e| anyhow!("Failed setting ctx json: {e}"))?;

        let invoke_js = format!(
            "(async () => {{ \
                if (typeof {entry_name} !== 'function') {{ \
                    throw new Error('Missing entrypoint function {entry_name}(ctx)'); \
                }} \
                const __ctx = JSON.parse(globalThis.__tgfucina_ctx_json); \
                return await {entry_name}(__ctx); \
            }})()"
        );

        let promise: Promise = ctx
            .eval(invoke_js.as_str())
            .catch(&ctx)
            .map_err(|e| anyhow!("Script invocation error: {}", format_caught(e)))?;

        let _val: Value = promise
            .into_future()
            .await
            .catch(&ctx)
            .map_err(|e| anyhow!("Script runtime error: {}", format_caught(e)))?;

        Ok(())
    });

    let outcome: Result<()> = match tokio::time::timeout(limits.timeout, run_fut).await {
        Ok(Ok(inner)) => inner,
        Ok(Err(job_err)) => Err(anyhow!("QuickJS runtime job error: {job_err}")),
        Err(_) => {
            cancel_flag.store(true, Ordering::Relaxed);
            Err(anyhow!(
                "Script execution timed out after {}s",
                limits.timeout.as_secs()
            ))
        }
    };

    let logs = shared.logs.lock().await.clone();
    let actions = shared.actions.lock().await.clone();
    let llm_calls = shared.llm_calls.load(Ordering::Relaxed);
    let llm_tokens = shared.llm_tokens.load(Ordering::Relaxed);

    match outcome {
        Ok(()) => ExecutionResult {
            ok: true,
            dry_run,
            duration_ms: started.elapsed().as_millis() as i64,
            logs,
            actions,
            llm_calls,
            llm_tokens,
            error: None,
        },
        Err(err) => ExecutionResult {
            ok: false,
            dry_run,
            duration_ms: started.elapsed().as_millis() as i64,
            logs,
            actions,
            llm_calls,
            llm_tokens,
            error: Some(err.to_string()),
        },
    }
}

#[derive(Deserialize, Default)]
struct JsHistoryOpts {
    limit: Option<usize>,
    #[serde(rename = "offsetId")]
    offset_id: Option<i32>,
    #[serde(rename = "minId")]
    min_id: Option<i32>,
    #[serde(rename = "sinceHours")]
    since_hours: Option<f64>,
    #[serde(rename = "sinceUnix")]
    since_unix: Option<i64>,
}

#[derive(Deserialize, Default)]
struct JsButtonSpec {
    text: String,
    data: Option<String>,
    url: Option<String>,
}

#[derive(Deserialize, Default)]
struct JsSendOpts {
    #[serde(rename = "parseMode")]
    parse_mode: Option<String>,
    #[serde(rename = "replyTo")]
    reply_to: Option<i32>,
    silent: Option<bool>,
    buttons: Option<Vec<Vec<JsButtonSpec>>>,
}

#[derive(Deserialize, Default)]
struct JsLlmOpts {
    #[serde(rename = "systemPrompt")]
    system_prompt: Option<String>,
    #[serde(rename = "maxTokens")]
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    #[serde(rename = "jsonMode")]
    json_mode: Option<bool>,
}

fn register_host_functions<'js>(
    ctx: &rquickjs::Ctx<'js>,
    shared: Arc<SharedRunState>,
) -> Result<()> {
    let globals = ctx.globals();

    // __host_log(level, msg)
    {
        let s = shared.clone();
        let f = Function::new(ctx.clone(), move |level: String, msg: String| {
            let s = s.clone();
            if let Ok(mut guard) = s.logs.try_lock() {
                if guard.len() < MAX_LOG_BYTES {
                    guard.push_str(&format!("[{level}] {msg}\n"));
                }
            };
        })
        .map_err(|e| anyhow!("Failed binding __host_log: {e}"))?;
        globals.set("__host_log", f)?;
    }

    // __host_tg_get_messages(opts_json)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |opts_json: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::ReadHistory) {
                        return host_err(e);
                    }
                    let opts: JsHistoryOpts = serde_json::from_str(&opts_json).unwrap_or_default();
                    let since_unix = opts.since_unix.or_else(|| {
                        opts.since_hours
                            .map(|h| Utc::now().timestamp() - (h.max(0.0) * 3600.0) as i64)
                    });
                    let q = HistoryQuery {
                        limit: opts.limit.unwrap_or(50).clamp(1, 500),
                        offset_id: opts.offset_id,
                        min_id: opts.min_id,
                        since_unix,
                    };
                    match s.tg.get_messages(&s.scope, q).await {
                        Ok(msgs) => host_ok(serde_json::to_value(msgs).unwrap_or_default()),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_tg_get_messages: {e}"))?;
        globals.set("__host_tg_get_messages", f)?;
    }

    // __host_tg_get_message(msg_id)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |msg_id: f64| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::ReadHistory) {
                        return host_err(e);
                    }
                    let id = msg_id as i32;
                    match s.tg.get_message_by_id(s.scope.chat_id, id).await {
                        Ok(Some(msg)) => {
                            if let Some(expected_thread) = s.scope.thread_id {
                                if msg.thread_id != expected_thread {
                                    return host_ok(serde_json::Value::Null);
                                }
                            }
                            host_ok(serde_json::to_value(msg).unwrap_or_default())
                        }
                        Ok(None) => host_ok(serde_json::Value::Null),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_tg_get_message: {e}"))?;
        globals.set("__host_tg_get_message", f)?;
    }

    // __host_tg_search_messages(query, limit)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |query: String, limit: f64| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::ReadHistory) {
                        return host_err(e);
                    }
                    let lim = (limit as usize).clamp(1, 100);
                    match s.tg.search_messages(&s.scope, &query, lim).await {
                        Ok(msgs) => host_ok(serde_json::to_value(msgs).unwrap_or_default()),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_tg_search_messages: {e}"))?;
        globals.set("__host_tg_search_messages", f)?;
    }

    // __host_tg_send_message(text, opts_json)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |text: String, opts_json: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.ensure_not_silent_runner("sendMessage") {
                        return host_err(e);
                    }
                    if let Err(e) = s.require_cap(Capability::SendMessage) {
                        return host_err(e);
                    }
                    if let Err(e) = s.consume_write_slot() {
                        return host_err(e);
                    }
                    let opts: JsSendOpts = serde_json::from_str(&opts_json).unwrap_or_default();
                    let keyboard = opts.buttons.map(|rows| {
                        InlineKeyboard::new(
                            rows.into_iter()
                                .map(|row| {
                                    row.into_iter()
                                        .map(|b| InlineButton {
                                            text: b.text,
                                            callback_data: b.data,
                                            url: b.url,
                                        })
                                        .collect()
                                })
                                .collect(),
                        )
                    });
                    let send_opts = SendOpts {
                        parse_mode: opts.parse_mode,
                        reply_to: opts.reply_to,
                        silent: opts.silent.unwrap_or(false),
                        script_label: Some(s.script_name.clone()),
                        script_id: Some(s.script_id),
                    };
                    if s.dry_run {
                        let preview = truncate_chars(&text, 240);
                        s.append_log("dry-run", &format!("Would sendMessage: {preview}"))
                            .await;
                        s.push_action(RecordedAction {
                            action: "send_message".into(),
                            simulated: true,
                            summary: format!("Send message ({} chars)", text.chars().count()),
                            details: serde_json::json!({
                                "chat_id": s.scope.chat_id,
                                "thread_id": s.scope.thread_id,
                                "text": text,
                                "reply_to": send_opts.reply_to,
                            }),
                        })
                        .await;
                        return host_ok(serde_json::json!({ "messageId": 0, "simulated": true }));
                    }
                    if s.shadow_mode {
                        let payload = serde_json::json!({
                            "text": text,
                            "reply_to": send_opts.reply_to,
                            "runner": s.runner,
                        });
                        let _ = s
                            .db
                            .record_shadow_output(
                                s.script_id,
                                None,
                                s.scope.chat_id,
                                s.scope.thread_id,
                                "send_message",
                                &payload.to_string(),
                            )
                            .await;
                        if let Some(ref cb) = s.control_bot {
                            let origin = OriginRef {
                                chat_id: s.scope.chat_id,
                                thread_id: s.scope.thread_id,
                                msg_id: send_opts.reply_to,
                            };
                            let card = format!(
                                "👻 <b>Shadow sendMessage</b> · <code>{}</code> (<code>{}</code>)\n\n{}",
                                escape_html(&s.script_name),
                                escape_html(&s.runner),
                                truncate_chars(&text, 2000),
                            );
                            let _ = cb.send(ControlTopic::Shadow, Some(&origin), &card, None).await;
                        }
                        s.push_action(RecordedAction {
                            action: "send_message".into(),
                            simulated: true,
                            summary: format!("Shadow sendMessage ({} chars)", text.chars().count()),
                            details: payload,
                        })
                        .await;
                        return host_ok(serde_json::json!({ "messageId": 0, "shadow": true }));
                    }
                    let send_res = if let Some(ref wg) = s.worker_gateway {
                        wg.send_message_with_buttons(
                            &s.scope,
                            &text,
                            send_opts,
                            keyboard.as_ref(),
                        )
                        .await
                    } else {
                        s.tg.send_message(&s.scope, &text, send_opts).await
                    };
                    match send_res {
                        Ok(msg_id) => {
                            s.push_action(RecordedAction {
                                action: "send_message".into(),
                                simulated: false,
                                summary: format!("Sent message #{msg_id}"),
                                details: serde_json::json!({
                                    "chat_id": s.scope.chat_id,
                                    "thread_id": s.scope.thread_id,
                                    "message_id": msg_id,
                                    "preview": truncate_chars(&text, 200),
                                }),
                            })
                            .await;
                            host_ok(serde_json::json!({ "messageId": msg_id, "simulated": false }))
                        }
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_tg_send_message: {e}"))?;
        globals.set("__host_tg_send_message", f)?;
    }

    // __host_tg_edit_message(msg_id, text, opts_json)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |msg_id: f64, text: String, opts_json: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.ensure_not_silent_runner("editMessage") {
                        return host_err(e);
                    }
                    if let Err(e) = s.require_cap(Capability::SendMessage) {
                        return host_err(e);
                    }
                    if let Err(e) = s.consume_write_slot() {
                        return host_err(e);
                    }
                    let id = msg_id as i32;
                    let opts: JsSendOpts = serde_json::from_str(&opts_json).unwrap_or_default();
                    let send_opts = SendOpts {
                        parse_mode: opts.parse_mode,
                        reply_to: None,
                        silent: opts.silent.unwrap_or(false),
                        script_label: Some(s.script_name.clone()),
                        script_id: Some(s.script_id),
                    };
                    if s.dry_run {
                        s.append_log(
                            "dry-run",
                            &format!("Would editMessage #{id}: {}", truncate_chars(&text, 200)),
                        )
                        .await;
                        s.push_action(RecordedAction {
                            action: "edit_message".into(),
                            simulated: true,
                            summary: format!("Edit message #{id}"),
                            details: serde_json::json!({ "msg_id": id, "text": text }),
                        })
                        .await;
                        return host_ok(serde_json::json!({ "ok": true, "simulated": true }));
                    }
                    if s.shadow_mode {
                        let payload = serde_json::json!({ "msg_id": id, "text": text, "runner": s.runner });
                        let _ = s
                            .db
                            .record_shadow_output(
                                s.script_id,
                                None,
                                s.scope.chat_id,
                                s.scope.thread_id,
                                "edit_message",
                                &payload.to_string(),
                            )
                            .await;
                        if let Some(ref cb) = s.control_bot {
                            let origin = OriginRef {
                                chat_id: s.scope.chat_id,
                                thread_id: s.scope.thread_id,
                                msg_id: Some(id),
                            };
                            let card = format!(
                                "👻 <b>Shadow editMessage #{id}</b> · <code>{}</code>\n\n{}",
                                escape_html(&s.script_name),
                                truncate_chars(&text, 2000),
                            );
                            let _ = cb.send(ControlTopic::Shadow, Some(&origin), &card, None).await;
                        }
                        s.push_action(RecordedAction {
                            action: "edit_message".into(),
                            simulated: true,
                            summary: format!("Shadow editMessage #{id}"),
                            details: payload,
                        })
                        .await;
                        return host_ok(serde_json::json!({ "ok": true, "shadow": true }));
                    }
                    match s.tg.edit_message(&s.scope, id, &text, send_opts).await {
                        Ok(()) => {
                            s.push_action(RecordedAction {
                                action: "edit_message".into(),
                                simulated: false,
                                summary: format!("Edited message #{id}"),
                                details: serde_json::json!({ "msg_id": id }),
                            })
                            .await;
                            host_ok(serde_json::json!({ "ok": true, "simulated": false }))
                        }
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_tg_edit_message: {e}"))?;
        globals.set("__host_tg_edit_message", f)?;
    }

    // __host_tg_react(msg_id, emoji)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |msg_id: f64, emoji_raw: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.ensure_not_silent_runner("react") {
                        return host_err(e);
                    }
                    if let Err(e) = s.require_cap(Capability::React) {
                        return host_err(e);
                    }
                    if let Err(e) = s.consume_write_slot() {
                        return host_err(e);
                    }
                    let id = msg_id as i32;
                    let trimmed = emoji_raw.trim();
                    let emoji = if trimmed.is_empty() {
                        DEFAULT_REACTION_EMOJI.to_string()
                    } else if trimmed.len() > 64 {
                        return host_err("Reaction emoji string is too long (max 64 bytes)");
                    } else {
                        trimmed.to_string()
                    };
                    if s.dry_run {
                        s.append_log("dry-run", &format!("Would react {emoji} on #{id}"))
                            .await;
                        s.push_action(RecordedAction {
                            action: "react".into(),
                            simulated: true,
                            summary: format!("React {emoji} on #{id}"),
                            details: serde_json::json!({ "msg_id": id, "emoji": emoji }),
                        })
                        .await;
                        return host_ok(
                            serde_json::json!({ "ok": true, "emoji": emoji, "simulated": true }),
                        );
                    }
                    if s.shadow_mode {
                        let payload = serde_json::json!({ "msg_id": id, "emoji": emoji, "runner": s.runner });
                        let _ = s
                            .db
                            .record_shadow_output(
                                s.script_id,
                                None,
                                s.scope.chat_id,
                                s.scope.thread_id,
                                "react",
                                &payload.to_string(),
                            )
                            .await;
                        if let Some(ref cb) = s.control_bot {
                            let origin = OriginRef {
                                chat_id: s.scope.chat_id,
                                thread_id: s.scope.thread_id,
                                msg_id: Some(id),
                            };
                            let card = format!(
                                "👻 <b>Shadow react</b> · <code>{}</code> would react {} on msg #{id}",
                                escape_html(&s.script_name),
                                escape_html(&emoji),
                            );
                            let _ = cb.send(ControlTopic::Shadow, Some(&origin), &card, None).await;
                        }
                        s.push_action(RecordedAction {
                            action: "react".into(),
                            simulated: true,
                            summary: format!("Shadow react {emoji} on #{id}"),
                            details: payload,
                        })
                        .await;
                        return host_ok(
                            serde_json::json!({ "ok": true, "emoji": emoji, "shadow": true }),
                        );
                    }
                    match s.tg.react(&s.scope, id, &emoji).await {
                        Ok(()) => {
                            s.push_action(RecordedAction {
                                action: "react".into(),
                                simulated: false,
                                summary: format!("Reacted {emoji} on #{id}"),
                                details: serde_json::json!({ "msg_id": id, "emoji": emoji }),
                            })
                            .await;
                            host_ok(
                                serde_json::json!({ "ok": true, "emoji": emoji, "simulated": false }),
                            )
                        }
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_tg_react: {e}"))?;
        globals.set("__host_tg_react", f)?;
    }

    // __host_notify_send(text) — private personal alert routed to Control Bot -> Script Notifications
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |text: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::NotifyOwner) {
                        return host_err(e);
                    }
                    if let Err(e) = s.consume_write_slot() {
                        return host_err(e);
                    }
                    if s.dry_run {
                        s.append_log(
                            "dry-run",
                            &format!("Would notify owner: {}", truncate_chars(&text, 200)),
                        )
                        .await;
                        s.push_action(RecordedAction {
                            action: "notify_owner".into(),
                            simulated: true,
                            summary: format!("Notify owner ({} chars)", text.chars().count()),
                            details: serde_json::json!({ "text": text }),
                        })
                        .await;
                        return host_ok(serde_json::json!({ "ok": true, "simulated": true }));
                    }
                    let origin = OriginRef {
                        chat_id: s.scope.chat_id,
                        thread_id: s.scope.thread_id,
                        msg_id: None,
                    };
                    let body = format!(
                        "🔔 <b>{}</b>\n{}",
                        escape_html(&s.script_name),
                        truncate_chars(&text, 3000)
                    );
                    if let Some(ref cb) = s.control_bot {
                        if let Err(err) = cb
                            .send(ControlTopic::Notifications, Some(&origin), &body, None)
                            .await
                        {
                            return host_err(err);
                        }
                    } else if let Err(err) = s.tg.send_saved_message(&body).await {
                        return host_err(err);
                    }
                    s.push_action(RecordedAction {
                        action: "notify_owner".into(),
                        simulated: false,
                        summary: format!("Notified owner ({} chars)", text.chars().count()),
                        details: serde_json::json!({ "preview": truncate_chars(&text, 200) }),
                    })
                    .await;
                    host_ok(serde_json::json!({ "ok": true, "simulated": false }))
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_notify_send: {e}"))?;
        globals.set("__host_notify_send", f)?;
    }

    // __host_db_exec(sql, params_json)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |sql: String, params_json: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::DbStorage) {
                        return host_err(e);
                    }
                    let params: Vec<serde_json::Value> =
                        serde_json::from_str(&params_json).unwrap_or_default();
                    let sb = match s.get_sandbox_db().await {
                        Ok(db) => db,
                        Err(e) => return host_err(e),
                    };
                    match sb.exec(&sql, &params).await {
                        Ok(summary) => {
                            if s.dry_run {
                                s.append_log(
                                    "dry-run",
                                    &format!("SandboxDB(isolated) exec: {}", truncate_chars(&sql, 120)),
                                )
                                .await;
                            }
                            host_ok(serde_json::to_value(summary).unwrap_or_default())
                        }
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_db_exec: {e}"))?;
        globals.set("__host_db_exec", f)?;
    }

    // __host_db_query(sql, params_json)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |sql: String, params_json: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::DbStorage) {
                        return host_err(e);
                    }
                    let params: Vec<serde_json::Value> =
                        serde_json::from_str(&params_json).unwrap_or_default();
                    let sb = match s.get_sandbox_db().await {
                        Ok(db) => db,
                        Err(e) => return host_err(e),
                    };
                    match sb.query(&sql, &params, false).await {
                        Ok(rows) => host_ok(serde_json::Value::Array(rows)),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_db_query: {e}"))?;
        globals.set("__host_db_query", f)?;
    }

    // __host_db_query_one(sql, params_json)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |sql: String, params_json: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::DbStorage) {
                        return host_err(e);
                    }
                    let params: Vec<serde_json::Value> =
                        serde_json::from_str(&params_json).unwrap_or_default();
                    let sb = match s.get_sandbox_db().await {
                        Ok(db) => db,
                        Err(e) => return host_err(e),
                    };
                    match sb.query_one(&sql, &params).await {
                        Ok(Some(row)) => host_ok(row),
                        Ok(None) => host_ok(serde_json::Value::Null),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_db_query_one: {e}"))?;
        globals.set("__host_db_query_one", f)?;
    }

    // __host_kv_get(key)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |key: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::KvStorage) {
                        return host_err(e);
                    }
                    match s.db.kv_get(s.script_id, &key).await {
                        Ok(Some(raw)) => {
                            let val =
                                serde_json::from_str::<serde_json::Value>(&raw).unwrap_or(serde_json::Value::String(raw));
                            host_ok(val)
                        }
                        Ok(None) => host_ok(serde_json::Value::Null),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_kv_get: {e}"))?;
        globals.set("__host_kv_get", f)?;
    }

    // __host_kv_set(key, value_json)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |key: String, value_json: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::KvStorage) {
                        return host_err(e);
                    }
                    if s.dry_run {
                        s.append_log(
                            "dry-run",
                            &format!("Would kv.set('{key}', {})", truncate_chars(&value_json, 120)),
                        )
                        .await;
                        return host_ok(serde_json::json!(true));
                    }
                    match s.db.kv_set(s.script_id, &key, &value_json).await {
                        Ok(()) => host_ok(serde_json::json!(true)),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_kv_set: {e}"))?;
        globals.set("__host_kv_set", f)?;
    }

    // __host_kv_delete(key)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |key: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::KvStorage) {
                        return host_err(e);
                    }
                    if s.dry_run {
                        s.append_log("dry-run", &format!("Would kv.delete('{key}')"))
                            .await;
                        return host_ok(serde_json::json!(true));
                    }
                    match s.db.kv_delete(s.script_id, &key).await {
                        Ok(deleted) => host_ok(serde_json::json!(deleted)),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_kv_delete: {e}"))?;
        globals.set("__host_kv_delete", f)?;
    }

    // __host_kv_list(prefix)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |prefix: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::KvStorage) {
                        return host_err(e);
                    }
                    let pref = if prefix.is_empty() {
                        None
                    } else {
                        Some(prefix.as_str())
                    };
                    match s.db.kv_list(s.script_id, pref).await {
                        Ok(rows) => {
                            let items: Vec<serde_json::Value> = rows
                                .into_iter()
                                .map(|r| {
                                    let val = serde_json::from_str::<serde_json::Value>(&r.value_json)
                                        .unwrap_or(serde_json::Value::String(r.value_json));
                                    serde_json::json!({ "key": r.key, "value": val })
                                })
                                .collect();
                            host_ok(serde_json::Value::Array(items))
                        }
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_kv_list: {e}"))?;
        globals.set("__host_kv_list", f)?;
    }

    // __host_kv_incr(key, delta)
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |key: String, delta: f64| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::KvStorage) {
                        return host_err(e);
                    }
                    if s.dry_run {
                        let cur = s
                            .db
                            .kv_get(s.script_id, &key)
                            .await
                            .ok()
                            .flatten()
                            .and_then(|v| serde_json::from_str::<f64>(&v).ok())
                            .unwrap_or(0.0);
                        s.append_log(
                            "dry-run",
                            &format!("Would kv.incr('{key}', {delta}) -> {}", cur + delta),
                        )
                        .await;
                        return host_ok(serde_json::json!(cur + delta));
                    }
                    match s.db.kv_incr(s.script_id, &key, delta).await {
                        Ok(next) => host_ok(serde_json::json!(next)),
                        Err(e) => host_err(e),
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_kv_incr: {e}"))?;
        globals.set("__host_kv_incr", f)?;
    }

    // __host_llm_complete(prompt, opts_json) — EXPLICIT AI CALL with daily quota & audit trail
    {
        let s = shared.clone();
        let f = Function::new(
            ctx.clone(),
            Async(move |prompt: String, opts_json: String| {
                let s = s.clone();
                async move {
                    if let Err(e) = s.require_cap(Capability::LlmCall) {
                        return host_err(e);
                    }
                    let opts: JsLlmOpts = serde_json::from_str(&opts_json).unwrap_or_default();
                    let prompt_preview = truncate_chars(&prompt, 160);

                    if s.dry_run {
                        s.append_log(
                            "dry-run",
                            &format!(
                                "[EXPLICIT LLM CALL - SIMULATED] Would call {}/{} with prompt: {}",
                                s.llm.provider_name(),
                                s.llm.model_name(),
                                prompt_preview
                            ),
                        )
                        .await;
                        s.push_action(RecordedAction {
                            action: "llm_complete".into(),
                            simulated: true,
                            summary: format!(
                                "Simulated LLM call ({}/{})",
                                s.llm.provider_name(),
                                s.llm.model_name()
                            ),
                            details: serde_json::json!({
                                "provider": s.llm.provider_name(),
                                "model": s.llm.model_name(),
                                "prompt_preview": prompt_preview,
                            }),
                        })
                        .await;
                        return host_ok(serde_json::json!({
                            "text": "[DRY-RUN: simulated LLM completion]",
                            "tokens": 0,
                            "simulated": true
                        }));
                    }

                    // Enforce daily per-script LLM budget
                    if s.daily_llm_call_limit <= 0 {
                        return host_err(
                            "LlmBudgetDisabled: SCRIPT_DAILY_LLM_CALL_LIMIT is 0; in-script LLM calls are disabled",
                        );
                    }
                    let used_24h = s
                        .db
                        .count_script_llm_calls_24h(s.script_id)
                        .await
                        .unwrap_or(i64::MAX);
                    if used_24h >= s.daily_llm_call_limit {
                        return host_err(format!(
                            "LlmDailyQuotaExceeded: script #{} used {}/{} LLM calls in the last 24h",
                            s.script_id, used_24h, s.daily_llm_call_limit
                        ));
                    }

                    let req = LlmRequest {
                        system_prompt: opts.system_prompt.unwrap_or_default(),
                        messages: vec![ChatTurn {
                            role: Role::User,
                            content: prompt,
                        }],
                        temperature: opts.temperature.unwrap_or(0.3).clamp(0.0, 1.5),
                        max_output_tokens: opts.max_tokens.unwrap_or(1024).clamp(64, 4096),
                        json_mode: opts.json_mode.unwrap_or(false),
                    };

                    let call_start = Instant::now();
                    match s.llm.complete(&req).await {
                        Ok(resp) => {
                            let latency_ms = call_start.elapsed().as_millis() as i64;
                            s.llm_calls.fetch_add(1, Ordering::Relaxed);
                            s.llm_tokens
                                .fetch_add(resp.total_tokens as i64, Ordering::Relaxed);

                            let _ = s
                                .db
                                .record_llm_usage(&NewLlmUsage {
                                    purpose: "script_llm_call".into(),
                                    script_id: Some(s.script_id),
                                    provider: s.llm.provider_name().into(),
                                    model: s.llm.model_name().into(),
                                    prompt_tokens: resp.prompt_tokens as i64,
                                    completion_tokens: resp.completion_tokens as i64,
                                    total_tokens: resp.total_tokens as i64,
                                    latency_ms,
                                    status: "ok".into(),
                                    error_code: None,
                                })
                                .await;

                            s.append_log(
                                "llm",
                                &format!(
                                    "[EXPLICIT LLM CALL] {}/{} — {} tokens ({}ms) | prompt: {}",
                                    s.llm.provider_name(),
                                    s.llm.model_name(),
                                    resp.total_tokens,
                                    latency_ms,
                                    prompt_preview
                                ),
                            )
                            .await;

                            s.push_action(RecordedAction {
                                action: "llm_complete".into(),
                                simulated: false,
                                summary: format!(
                                    "LLM call {}/{} ({} tokens)",
                                    s.llm.provider_name(),
                                    s.llm.model_name(),
                                    resp.total_tokens
                                ),
                                details: serde_json::json!({
                                    "provider": s.llm.provider_name(),
                                    "model": s.llm.model_name(),
                                    "tokens": resp.total_tokens,
                                    "latency_ms": latency_ms,
                                    "prompt_preview": prompt_preview,
                                }),
                            })
                            .await;

                            host_ok(serde_json::json!({
                                "text": resp.text,
                                "tokens": resp.total_tokens,
                                "simulated": false
                            }))
                        }
                        Err(err) => {
                            let latency_ms = call_start.elapsed().as_millis() as i64;
                            let _ = s
                                .db
                                .record_llm_usage(&NewLlmUsage {
                                    purpose: "script_llm_call".into(),
                                    script_id: Some(s.script_id),
                                    provider: s.llm.provider_name().into(),
                                    model: s.llm.model_name().into(),
                                    prompt_tokens: 0,
                                    completion_tokens: 0,
                                    total_tokens: 0,
                                    latency_ms,
                                    status: "error".into(),
                                    error_code: Some(err.error_code().into()),
                                })
                                .await;
                            host_err(err)
                        }
                    }
                }
            }),
        )
        .map_err(|e| anyhow!("Failed binding __host_llm_complete: {e}"))?;
        globals.set("__host_llm_complete", f)?;
    }

    Ok(())
}

fn format_caught(err: CaughtError<'_>) -> String {
    match err {
        CaughtError::Error(e) => e.to_string(),
        CaughtError::Exception(ex) => {
            let msg = ex.message().unwrap_or_default();
            let stack = ex.stack().unwrap_or_default();
            if stack.trim().is_empty() {
                msg
            } else {
                format!("{msg}\n{stack}")
            }
        }
        CaughtError::Value(v) => format!("Thrown value: {v:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::NewScript;
    use crate::tg::{MockTgGateway, TgReactionCount};

    fn test_llm() -> LlmClient {
        LlmClient::new("gemini", "gemini-2.5-flash".into(), "test-key".into(), None, false).unwrap()
    }

    fn default_limits() -> SandboxLimits {
        SandboxLimits {
            memory_limit_bytes: 8 * 1024 * 1024,
            timeout: Duration::from_secs(3),
            max_writes: 5,
            daily_llm_call_limit: 5,
            sandbox_db_dir: std::env::temp_dir().join("tgfucina_unit_sandboxes"),
            sandbox_db_max_mb: 2,
        }
    }

    #[tokio::test]
    async fn validates_syntax_and_entrypoints() {
        assert!(validate_script("async function run(ctx) { return 1; }", "one_shot")
            .await
            .is_ok());
        assert!(validate_script("async function wrong(ctx) {}", "one_shot")
            .await
            .is_err());
        assert!(validate_script("function broken( {", "one_shot")
            .await
            .is_err());
    }

    #[tokio::test]
    async fn enforces_timeout_and_memory_limits() {
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());

        // Infinite loop must time out cleanly
        let loop_script = db
            .create_script(&NewScript {
                name: "spin".into(),
                description: "loop".into(),
                prompt: "loop".into(),
                code: "async function run(ctx) { while(true) {} }".into(),
                chat_id: -1001,
                thread_id: None,
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec![],
                max_writes_per_run: 1,
            })
            .await
            .unwrap();

        let res = execute_script(
            &loop_script,
            EntryPoint::Run,
            None,
            false,
            SandboxLimits {
                timeout: Duration::from_millis(250),
                ..default_limits()
            },
            db.clone(),
            tg.clone(),
            test_llm(),
        )
        .await;
        assert!(!res.ok);

        // OOM allocation must fail cleanly without crashing the host
        let oom_script = db
            .create_script(&NewScript {
                name: "oom".into(),
                description: "oom".into(),
                prompt: "oom".into(),
                code: "async function run(ctx) { const a = []; while(true) { a.push('x'.repeat(1024 * 256)); } }".into(),
                chat_id: -1001,
                thread_id: None,
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec![],
                max_writes_per_run: 1,
            })
            .await
            .unwrap();

        let res2 = execute_script(
            &oom_script,
            EntryPoint::Run,
            None,
            false,
            SandboxLimits {
                memory_limit_bytes: 4 * 1024 * 1024,
                timeout: Duration::from_secs(3),
                ..default_limits()
            },
            db,
            tg,
            test_llm(),
        )
        .await;
        assert!(!res2.ok);
    }

    #[tokio::test]
    async fn enforces_capabilities_dry_run_and_leaderboard_end_to_end() {
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        {
            let mut st = tg.state.lock().await;
            st.messages.push(TgMessage {
                id: 10,
                chat_id: -100500,
                thread_id: 77,
                sender_id: Some(1),
                sender_name: "Alice".into(),
                sender_username: Some("alice".into()),
                sender_is_bot: false,
                text: "Shipped PR #1".into(),
                date_unix: 1_700_000_000,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![TgReactionCount {
                    emoji: "🔥".into(),
                    count: 3,
                }],
            });
            st.messages.push(TgMessage {
                id: 11,
                chat_id: -100500,
                thread_id: 77,
                sender_id: Some(2),
                sender_name: "Bob".into(),
                sender_username: Some("bob".into()),
                sender_is_bot: false,
                text: "Nice!".into(),
                date_unix: 1_700_000_010,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![],
            });
            // Different thread must not be visible
            st.messages.push(TgMessage {
                id: 12,
                chat_id: -100500,
                thread_id: 99,
                sender_id: Some(3),
                sender_name: "Charlie".into(),
                sender_username: None,
                sender_is_bot: false,
                text: "Other topic".into(),
                date_unix: 1_700_000_020,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![],
            });
        }

        // Script attempting to edit a human message (not sent by tgfucina) fails with PermissionDenied
        let denied = db
            .create_script(&NewScript {
                name: "bad-edit".into(),
                description: "tries editing owner message".into(),
                prompt: "edit".into(),
                code: "async function run(ctx) { await tg.editMessage(10, 'hacked'); }".into(),
                chat_id: -100500,
                thread_id: Some(77),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["send_message".into()],
                max_writes_per_run: 1,
            })
            .await
            .unwrap();

        let denied_res = execute_script(
            &denied,
            EntryPoint::Run,
            None,
            false,
            default_limits(),
            db.clone(),
            tg.clone(),
            test_llm(),
        )
        .await;
        assert!(!denied_res.ok);
        assert!(denied_res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("PermissionDenied"));

        // Script attempting tg.react supports any emoji (defaulting to 🤖 when omitted) and tg.deleteMessage does not exist
        let react_script = db
            .create_script(&NewScript {
                name: "flexible-react".into(),
                description: "reacts with default and custom emojis".into(),
                prompt: "react".into(),
                code: "async function run(ctx) { if (typeof tg.deleteMessage !== 'undefined') throw new Error('deleteMessage must not exist'); await tg.react(10); await tg.react(10, '🔥'); }".into(),
                chat_id: -100500,
                thread_id: Some(77),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["react".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();
        let react_res = execute_script(
            &react_script,
            EntryPoint::Run,
            None,
            false,
            default_limits(),
            db.clone(),
            tg.clone(),
            test_llm(),
        )
        .await;
        assert!(react_res.ok, "react_res failed: {:?}", react_res.error);
        {
            let mut st = tg.state.lock().await;
            assert_eq!(st.sent_actions.len(), 2);
            assert_eq!(st.sent_actions[0].kind, "react");
            assert_eq!(st.sent_actions[0].payload, "🤖");
            assert_eq!(st.sent_actions[1].kind, "react");
            assert_eq!(st.sent_actions[1].payload, "🔥");
            st.sent_actions.clear();
        }

        // Real leaderboard script: read thread 77, weight messages + reactions, store in KV, send HTML
        let board_code = r#"
        async function run(ctx) {
            const msgs = await tg.getMessages({ limit: 50 });
            const scores = {};
            for (const m of msgs) {
                if (m.sender_is_bot) continue;
                const rx = (m.reactions || []).reduce((acc, r) => acc + r.count, 0);
                scores[m.sender_name] = (scores[m.sender_name] || 0) + 1 + rx * 2;
            }
            await kv.set("latest_scores", scores);
            const ranked = Object.entries(scores).sort((a, b) => b[1] - a[1]);
            const lines = ranked.map(([name, pts], i) => `${i + 1}. <b>${escapeHtml(name)}</b>: ${pts} pts`);
            await tg.sendMessage(`<b>Leaderboard</b>\n` + lines.join("\n"));
            log.info("Ranked", ranked.length, "members");
        }
        "#;

        let board = db
            .create_script(&NewScript {
                name: "topic-leaderboard".into(),
                description: "Ranks topic activity".into(),
                prompt: "Leaderboard".into(),
                code: board_code.into(),
                chat_id: -100500,
                thread_id: Some(77),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec![
                    "read_history".into(),
                    "kv_storage".into(),
                    "send_message".into(),
                ],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();

        // Dry run must simulate sendMessage and NOT touch mock sent_actions
        let dry = execute_script(
            &board,
            EntryPoint::Run,
            None,
            true,
            default_limits(),
            db.clone(),
            tg.clone(),
            test_llm(),
        )
        .await;
        assert!(dry.ok, "dry run failed: {:?}", dry.error);
        assert_eq!(dry.actions.len(), 1);
        assert!(dry.actions[0].simulated);
        assert!(tg.state.lock().await.sent_actions.is_empty());

        // Real run posts to chat -100500 / thread 77 and excludes Charlie (thread 99)
        let real = execute_script(
            &board,
            EntryPoint::Run,
            None,
            false,
            default_limits(),
            db.clone(),
            tg.clone(),
            test_llm(),
        )
        .await;
        assert!(real.ok, "real run failed: {:?}", real.error);
        let actions = tg.state.lock().await.sent_actions.clone();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].chat_id, -100500);
        assert_eq!(actions[0].thread_id, Some(77));
        assert!(actions[0].payload.contains("⚒️ <b>tgfucina</b> · <code>topic-leaderboard</code>"));
        assert!(actions[0].payload.contains("Alice</b>: 7 pts"));
        assert!(actions[0].payload.contains("Bob</b>: 1 pts"));
        assert!(!actions[0].payload.contains("Charlie"));
        assert!(db.kv_get(board.id, "latest_scores").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn explicit_in_script_llm_call_is_audited_and_budget_capped() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{ "message": { "content": "Concise summary of chat." } }],
                "usage": { "prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30 }
            })))
            .mount(&server)
            .await;

        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let llm = LlmClient::new(
            "openai",
            "gpt-4o-mini".into(),
            "sk-test".into(),
            Some(server.uri()),
            false,
        )
        .unwrap();

        let script = db
            .create_script(&NewScript {
                name: "ai-digest".into(),
                description: "Summarizes messages with explicit llm_call".into(),
                prompt: "Summarize".into(),
                code: r#"
                async function run(ctx) {
                    const out = await llm.complete("Summarize today's highlights");
                    log.info("Got summary:", out.text);
                }
                "#
                .into(),
                chat_id: -100500,
                thread_id: Some(77),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["llm_call".into()],
                max_writes_per_run: 1,
            })
            .await
            .unwrap();

        // Dry run simulates LLM call without hitting mock server or spending tokens
        let dry = execute_script(
            &script,
            EntryPoint::Run,
            None,
            true,
            SandboxLimits {
                daily_llm_call_limit: 1,
                ..default_limits()
            },
            db.clone(),
            tg.clone(),
            llm.clone(),
        )
        .await;
        assert!(dry.ok, "dry run failed: {:?}", dry.error);
        assert_eq!(dry.llm_calls, 0);
        assert!(dry.logs.contains("[EXPLICIT LLM CALL - SIMULATED]"));
        assert_eq!(dry.actions.len(), 1);
        assert!(dry.actions[0].simulated);

        // First live run succeeds, logs explicitly, and records 30 tokens
        let live1 = execute_script(
            &script,
            EntryPoint::Run,
            None,
            false,
            SandboxLimits {
                daily_llm_call_limit: 1,
                ..default_limits()
            },
            db.clone(),
            tg.clone(),
            llm.clone(),
        )
        .await;
        assert!(live1.ok, "live1 failed: {:?}", live1.error);
        assert_eq!(live1.llm_calls, 1);
        assert_eq!(live1.llm_tokens, 30);
        assert!(live1.logs.contains("[EXPLICIT LLM CALL]"));
        assert_eq!(live1.actions[0].action, "llm_complete");
        assert!(!live1.actions[0].simulated);

        // Second live run hits daily quota (1/day) and fails cleanly
        let live2 = execute_script(
            &script,
            EntryPoint::Run,
            None,
            false,
            SandboxLimits {
                daily_llm_call_limit: 1,
                ..default_limits()
            },
            db,
            tg,
            llm,
        )
        .await;
        assert!(!live2.ok);
        assert!(live2
            .error
            .as_deref()
            .unwrap_or("")
            .contains("LlmDailyQuotaExceeded"));
    }

    #[tokio::test]
    async fn userbot_silent_blocks_public_writes_and_allows_notify_owner() {
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let cb = ControlBot::new_disabled(db.clone());
        let llm =
            LlmClient::new("gemini", "gemini-2.5-flash".into(), "k".into(), None, false).unwrap();

        // Even if a script somehow attempts sendMessage under userbot:silent, runtime blocks it
        let mut bad_script = db
            .create_script(&NewScript {
                name: "silent-try-send".into(),
                description: "tries public send".into(),
                prompt: "send".into(),
                code: "async function run(ctx) { await tg.sendMessage('nope'); }".into(),
                chat_id: -1001,
                thread_id: Some(1),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["send_message".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();
        bad_script.runner = "userbot:silent".into();
        let res = execute_script_v2(
            &bad_script,
            EntryPoint::Run,
            None,
            false,
            default_limits(),
            db.clone(),
            tg.clone(),
            llm.clone(),
            None,
            SandboxRuntimeExtras {
                control_bot: Some(cb.clone()),
                ..Default::default()
            },
        )
        .await;
        assert!(!res.ok);
        assert!(res
            .error
            .as_deref()
            .unwrap_or("")
            .contains("userbot:silent"));
        assert!(tg.state.lock().await.sent_actions.is_empty());

        // Valid userbot:silent script using notify.send() routes private alert to Control Bot Notifications
        let good_script = db
            .create_script(&NewScript {
                name: "silent-watcher".into(),
                description: "notifies owner privately".into(),
                prompt: "watch".into(),
                code: "async function run(ctx) { await notify.send('Deal found: 50% off'); }".into(),
                chat_id: -1001,
                thread_id: Some(1),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["notify_owner".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();
        assert_eq!(good_script.runner, "userbot:silent");
        let ok_res = execute_script_v2(
            &good_script,
            EntryPoint::Run,
            None,
            false,
            default_limits(),
            db,
            tg.clone(),
            llm,
            None,
            SandboxRuntimeExtras {
                control_bot: Some(cb.clone()),
                ..Default::default()
            },
        )
        .await;
        assert!(ok_res.ok, "silent notify failed: {:?}", ok_res.error);
        assert!(tg.state.lock().await.sent_actions.is_empty());
        let log = cb.sent_log.lock().await.clone();
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].topic, ControlTopic::Notifications);
        assert!(log[0].html.contains("Deal found: 50% off"));
    }
}
