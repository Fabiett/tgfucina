use crate::config::Config;
use crate::control_bot::{ControlBot, ControlTopic, OriginRef};
use crate::db::{Db, NewErrorLog, NewScriptRun, ScriptRow};
use crate::format::{escape_html, is_branded_bot_message, truncate_chars};
use crate::generator::{
    diagnose_error_and_propose_fix, next_cron_occurrence, normalize_and_validate_cron,
};
use crate::llm::LlmClient;
use crate::sandbox::capabilities::{parse_capabilities, validate_runner_and_capabilities};
use crate::sandbox::{
    execute_script_v2, validate_script, CallbackContextPayload, EntryPoint, ExecutionResult,
    SandboxLimits, SandboxRuntimeExtras,
};
use crate::tg::bot_api::BotCallbackQuery;
use crate::tg::{InlineButton, InlineKeyboard, ScriptScope, TgGateway, TgMessage};
use crate::web_search::WebSearchClient;
use crate::worker_pool::{WorkerEventSink, WorkerPool};
use anyhow::{Context, Result};
use async_trait::async_trait;
use regex::Regex;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{watch, Mutex, Semaphore};

pub const CIRCUIT_BREAKER_THRESHOLD: i64 = 5;

#[derive(Default)]
struct ActiveRateState {
    global_timestamps: VecDeque<Instant>,
    per_script_timestamps: HashMap<i64, VecDeque<Instant>>,
    last_chat_action: HashMap<(i64, i64), Instant>,
}

pub struct Runner {
    pub config: Config,
    pub db: Db,
    pub tg: Arc<dyn TgGateway>,
    pub llm: LlmClient,
    pub control_bot: Arc<ControlBot>,
    pub worker_pool: Arc<WorkerPool>,
    pub web_search: WebSearchClient,
    pub concurrency: Arc<Semaphore>,
    pub shutdown_tx: watch::Sender<Option<String>>,
    pub started_at: Instant,
    active_rates: Mutex<ActiveRateState>,
}

impl Runner {
    pub fn new(
        config: Config,
        db: Db,
        tg: Arc<dyn TgGateway>,
        llm: LlmClient,
        shutdown_tx: watch::Sender<Option<String>>,
        started_at: Instant,
    ) -> Arc<Self> {
        let control_bot = match config.control_bot_token.as_ref() {
            Some(tok) => ControlBot::new(
                tok.expose(),
                config.control_bot_owner_id,
                db.clone(),
                config.http_force_ipv4,
            )
            .unwrap_or_else(|err| {
                tracing::error!(error = %err, "Failed creating ControlBot client; falling back to disabled mode");
                ControlBot::new_disabled(db.clone())
            }),
            None => ControlBot::new_disabled(db.clone()),
        };
        let worker_pool = WorkerPool::new(db.clone(), tg.clone(), config.http_force_ipv4);
        let web_search = WebSearchClient::from_config(&config);
        let concurrency = Arc::new(Semaphore::new(config.script_max_concurrent.max(1)));
        Arc::new(Self {
            config,
            db,
            tg,
            llm,
            control_bot,
            worker_pool,
            web_search,
            concurrency,
            shutdown_tx,
            started_at,
            active_rates: Mutex::new(ActiveRateState::default()),
        })
    }

    pub fn request_shutdown(&self, reason: impl Into<String>) {
        let _ = self.shutdown_tx.send(Some(reason.into()));
    }

    pub fn sandbox_limits(&self, timeout_secs: u64) -> SandboxLimits {
        SandboxLimits {
            memory_limit_bytes: self.config.script_memory_limit_bytes(),
            timeout: Duration::from_secs(timeout_secs),
            max_writes: self.config.script_max_writes_per_run,
            daily_llm_call_limit: self.config.script_daily_llm_call_limit,
            sandbox_db_dir: self.config.sandbox_db_dir.clone(),
            sandbox_db_max_mb: self.config.script_db_max_mb,
        }
    }

    /// Validates a draft/paused script and marks it `active`, computing `next_run_at` for cron jobs.
    pub async fn approve_script(&self, script_id: i64) -> Result<ScriptRow> {
        let script = self
            .db
            .get_script(script_id)
            .await?
            .with_context(|| format!("Script #{script_id} not found"))?;

        let caps = parse_capabilities(&script.capabilities())?;
        validate_runner_and_capabilities(&script.runner, &caps)?;
        validate_script(&script.code, &script.trigger_kind).await?;

        let next_run_at = if matches!(script.trigger_kind.as_str(), "cron" | "hybrid") {
            let expr = script
                .cron_expr
                .as_deref()
                .context("Cron script missing cron_expr")?;
            let _ = normalize_and_validate_cron(expr)?;
            Some(next_cron_occurrence(expr)?.to_rfc3339())
        } else {
            None
        };

        self.db
            .approve_script(script_id, next_run_at.as_deref())
            .await
    }

    /// Executes a script inside the QuickJS sandbox locked to its primary scope.
    pub async fn execute_and_record(
        &self,
        script: &ScriptRow,
        entry: EntryPoint,
        trigger_source: &str,
        incoming_msg: Option<TgMessage>,
        dry_run: bool,
    ) -> Result<ExecutionResult> {
        self.execute_and_record_in_scope(
            script,
            entry,
            trigger_source,
            incoming_msg,
            dry_run,
            None,
        )
        .await
    }

    /// Executes a script inside the QuickJS sandbox (optionally targeting an attached
    /// shared-sandbox scope), records audit telemetry in `script_runs`, updates error
    /// counters / circuit breaker, and on live errors posts an instant error card and
    /// edits it in place once LLM diagnosis completes.
    pub async fn execute_and_record_in_scope(
        &self,
        script: &ScriptRow,
        entry: EntryPoint,
        trigger_source: &str,
        incoming_msg: Option<TgMessage>,
        dry_run: bool,
        scope_override: Option<ScriptScope>,
    ) -> Result<ExecutionResult> {
        let _permit = self
            .concurrency
            .clone()
            .acquire_owned()
            .await
            .context("Execution concurrency semaphore closed")?;

        let timeout_secs = match entry {
            EntryPoint::OnMessage | EntryPoint::OnCallback => self.config.script_hook_timeout_secs,
            EntryPoint::OnSchedule | EntryPoint::Run => self.config.script_job_timeout_secs,
        };

        let limits = self.sandbox_limits(timeout_secs);
        let effective_scope = scope_override.unwrap_or(ScriptScope {
            chat_id: script.chat_id,
            thread_id: script.thread_id,
        });

        // Elevated safeguard: enforce per-script & global rate limits + per-chat cooldown for live userbot:active
        if !dry_run && script.runner == "userbot:active" && !script.is_shadow() {
            if let Err(limit_reason) = self
                .check_and_record_active_rate(script, effective_scope.chat_id)
                .await
            {
                let _ = self.db.set_script_status(script.id, "paused").await;
                let _ = self
                    .db
                    .record_error_log(&NewErrorLog {
                        level: "warn".into(),
                        source: "safeguard:userbot_active".into(),
                        error_code: Some("rate_limit_auto_pause".into()),
                        script_id: Some(script.id),
                        chat_id: Some(effective_scope.chat_id),
                        message: limit_reason.clone(),
                    })
                    .await;
                let origin = OriginRef {
                    chat_id: effective_scope.chat_id,
                    thread_id: effective_scope.thread_id,
                    msg_id: incoming_msg.as_ref().map(|m| m.id),
                };
                let alert = format!(
                    "⚠️ <b>userbot:active Safeguard Triggered — Script Auto-Paused</b>\n\
                    Script: <code>{}</code>\nReason: {}",
                    escape_html(&script.name),
                    escape_html(&limit_reason)
                );
                let _ = self
                    .control_bot
                    .send(ControlTopic::Alerts, Some(&origin), &alert, None)
                    .await;
                return Ok(ExecutionResult {
                    ok: false,
                    dry_run: false,
                    duration_ms: 0,
                    logs: String::new(),
                    actions: Vec::new(),
                    llm_calls: 0,
                    llm_tokens: 0,
                    error: Some(limit_reason),
                });
            }
        }

        // Choose execution gateway: WorkerBotGateway for bot:<alias>, Userbot MTProto for userbot:*
        let (exec_tg, worker_gw): (Arc<dyn TgGateway>, Option<Arc<crate::worker_pool::WorkerBotGateway>>) =
            if let Some(alias) = script.worker_alias() {
                if dry_run {
                    (self.tg.clone(), None)
                } else if let Some(wg) = self.worker_pool.get_gateway(alias).await {
                    let as_trait: Arc<dyn TgGateway> = wg.clone();
                    (as_trait, Some(wg))
                } else {
                    let err_msg = format!(
                        "Worker bot 'bot:{alias}' is not online or not configured (check Worker Bots in Web Dashboard)"
                    );
                    let origin = OriginRef {
                        chat_id: effective_scope.chat_id,
                        thread_id: effective_scope.thread_id,
                        msg_id: incoming_msg.as_ref().map(|m| m.id),
                    };
                    let _ = self
                        .control_bot
                        .send(
                            ControlTopic::Alerts,
                            Some(&origin),
                            &format!(
                                "🚨 <b>Worker Offline</b> · <code>{}</code>\n{}",
                                escape_html(&script.name),
                                escape_html(&err_msg)
                            ),
                            None,
                        )
                        .await;
                    return Ok(ExecutionResult {
                        ok: false,
                        dry_run: false,
                        duration_ms: 0,
                        logs: String::new(),
                        actions: Vec::new(),
                        llm_calls: 0,
                        llm_tokens: 0,
                        error: Some(err_msg),
                    });
                }
            } else {
                (self.tg.clone(), None)
            };

        let result = execute_script_v2(
            script,
            entry,
            incoming_msg.clone(),
            dry_run,
            limits,
            self.db.clone(),
            exec_tg,
            self.llm.clone(),
            Some(effective_scope.clone()),
            SandboxRuntimeExtras {
                control_bot: Some(self.control_bot.clone()),
                worker_gateway: worker_gw,
                shadow_mode_override: None,
                callback: None,
            },
        )
        .await;

        let actions_json = serde_json::to_string(&result.actions).unwrap_or_else(|_| "[]".into());
        let status_str = if result.ok { "ok" } else { "error" };

        if result.llm_calls > 0 {
            tracing::info!(
                script_id = script.id,
                script_name = %script.name,
                dry_run,
                llm_calls = result.llm_calls,
                llm_tokens = result.llm_tokens,
                "Script executed explicit in-script llm.complete() call(s)"
            );
        }

        let run_id = self
            .db
            .record_script_run(&NewScriptRun {
                script_id: script.id,
                trigger_source: trigger_source.to_string(),
                dry_run,
                status: status_str.to_string(),
                duration_ms: result.duration_ms,
                logs_text: result.logs.clone(),
                actions_json,
                llm_calls: result.llm_calls,
                llm_tokens: result.llm_tokens,
                error_message: result.error.clone(),
            })
            .await
            .ok();

        if !dry_run {
            let next_run_at = if trigger_source == "cron" {
                script
                    .cron_expr
                    .as_deref()
                    .and_then(|expr| next_cron_occurrence(expr).ok())
                    .map(|dt| dt.to_rfc3339())
            } else {
                None
            };

            let consecutive = self
                .db
                .update_script_after_run(script.id, result.ok, next_run_at.as_deref())
                .await
                .unwrap_or(0);

            if !result.ok {
                let err_text = result.error.clone().unwrap_or_else(|| "Unknown error".into());
                let _ = self
                    .db
                    .record_error_log(&NewErrorLog {
                        level: "error".into(),
                        source: format!("script:{trigger_source}"),
                        error_code: Some("script_execution_failed".into()),
                        script_id: Some(script.id),
                        chat_id: Some(effective_scope.chat_id),
                        message: truncate_chars(&err_text, 600),
                    })
                    .await;

                let paused_by_breaker = consecutive >= CIRCUIT_BREAKER_THRESHOLD
                    || err_text.contains("FLOOD_WAIT");
                if paused_by_breaker {
                    let _ = self.db.set_script_status(script.id, "errored").await;
                    tracing::warn!(
                        script_id = script.id,
                        consecutive,
                        "Circuit breaker / flood-wait tripped; script auto-paused"
                    );
                }

                // 1. Post instant crash card EXCLUSIVELY to Control Bot -> Alerts & Self-Healing
                let origin = OriginRef {
                    chat_id: effective_scope.chat_id,
                    thread_id: effective_scope.thread_id,
                    msg_id: incoming_msg.as_ref().map(|m| m.id),
                };
                let instant_card = crate::commands::format_concise_error_diagnosing_card(
                    script,
                    &err_text,
                    &result.logs,
                    paused_by_breaker,
                    consecutive,
                );
                let sent_msg_id = self
                    .control_bot
                    .send(ControlTopic::Alerts, Some(&origin), &instant_card, None)
                    .await
                    .ok();

                // 2. Diagnose via Tier 2 (Anthropic) and propose a versioned fix (never receives raw chat history)
                let fix_proposal = diagnose_error_and_propose_fix(
                    &self.db,
                    &self.llm,
                    script,
                    run_id,
                    trigger_source,
                    &err_text,
                    &result.logs,
                )
                .await
                .ok();

                let card = crate::commands::format_concise_error_fix_card(
                    script,
                    &err_text,
                    &result.logs,
                    fix_proposal.as_ref(),
                    paused_by_breaker,
                    consecutive,
                );

                let buttons = fix_proposal.as_ref().map(|fp| {
                    InlineKeyboard::new(vec![vec![
                        InlineButton::callback("✅ Apply Fix", format!("fix:apply:{}", fp.id)),
                        InlineButton::callback("⏪ Rollback", format!("fix:rollback:{}", script.id)),
                        InlineButton::callback("✖️ Dismiss", format!("fix:dismiss:{}", fp.id)),
                    ]])
                });

                // 3. Edit the Control Bot alert in place (falling back to a fresh Control Bot send)
                if let Some(mid) = sent_msg_id {
                    let _ = self
                        .control_bot
                        .edit(ControlTopic::Alerts, mid, Some(&origin), &card, buttons.as_ref())
                        .await;
                    if let Some(ref fp) = fix_proposal {
                        let _ = self
                            .db
                            .set_fix_proposal_bot_msg(fp.id, mid as i64)
                            .await;
                    }
                } else if let Ok(mid) = self
                    .control_bot
                    .send(ControlTopic::Alerts, Some(&origin), &card, buttons.as_ref())
                    .await
                {
                    if let Some(ref fp) = fix_proposal {
                        let _ = self
                            .db
                            .set_fix_proposal_bot_msg(fp.id, mid as i64)
                            .await;
                    }
                }
            }
        }

        Ok(result)
    }

    async fn check_and_record_active_rate(&self, script: &ScriptRow, chat_id: i64) -> Result<(), String> {
        let mut st = self.active_rates.lock().await;
        let now = Instant::now();
        let one_hour = Duration::from_secs(3600);

        while st
            .global_timestamps
            .front()
            .is_some_and(|t| now.duration_since(*t) > one_hour)
        {
            st.global_timestamps.pop_front();
        }
        let global_cap = self.config.userbot_active_global_rate_limit_per_hour.max(1) as usize;
        if st.global_timestamps.len() >= global_cap {
            return Err(format!(
                "Global userbot:active hourly ceiling reached ({global_cap}/hr)"
            ));
        }

        let per_script = st.per_script_timestamps.entry(script.id).or_default();
        while per_script
            .front()
            .is_some_and(|t| now.duration_since(*t) > one_hour)
        {
            per_script.pop_front();
        }
        let script_cap = script.rate_limit_per_hour.max(1) as usize;
        if per_script.len() >= script_cap {
            return Err(format!(
                "Per-script hourly rate limit reached ({script_cap}/hr)"
            ));
        }

        let cooldown = Duration::from_secs(
            script
                .cooldown_secs
                .max(self.config.userbot_active_default_cooldown_secs)
                .max(1) as u64,
        );
        if let Some(last) = st.last_chat_action.get(&(script.id, chat_id)) {
            if now.duration_since(*last) < cooldown {
                return Err(format!(
                    "Per-chat cooldown active ({}s) for userbot:active",
                    cooldown.as_secs()
                ));
            }
        }

        st.global_timestamps.push_back(now);
        st.per_script_timestamps
            .entry(script.id)
            .or_default()
            .push_back(now);
        st.last_chat_action.insert((script.id, chat_id), now);
        Ok(())
    }

    /// Routes an incoming MTProto message to either strict owner commands (`.script`, `.ask`, `.help`
    /// at start-of-message — never replying directly in-chat) or matching `userbot:silent` / `userbot:active` hooks.
    pub async fn handle_incoming_message(self: &Arc<Self>, msg: TgMessage, self_user_id: i64) {
        // Never act on forwarded messages (neither commands nor onMessage script triggers)
        if msg.is_forwarded {
            return;
        }

        // Never self-trigger on tgfucina's own branded messages
        if is_branded_bot_message(&msg.text) {
            return;
        }

        let is_owner = msg.outgoing;
        let is_admin_dm = msg
            .sender_id
            .is_some_and(|sid| self.config.is_admin(sid) && msg.chat_id == sid);

        if (is_owner || is_admin_dm) && crate::commands::is_known_command(&msg.text) {
            // Always fetch the replied-to message (if any) so commands have full local context
            let replied_msg = match msg.reply_to_msg_id {
                Some(rid) => self
                    .tg
                    .get_message_by_id(msg.chat_id, rid)
                    .await
                    .ok()
                    .flatten(),
                None => None,
            };

            if let Err(err) =
                crate::commands::handle_command(self, &msg, self_user_id, replied_msg.as_ref())
                    .await
            {
                tracing::warn!(error = %err, chat_id = msg.chat_id, "Failed handling command");
                let origin = OriginRef {
                    chat_id: msg.chat_id,
                    thread_id: if msg.thread_id > 0 { Some(msg.thread_id) } else { None },
                    msg_id: Some(msg.id),
                };
                let err_html = format!(
                    "❌ <code>{}</code>",
                    escape_html(&truncate_chars(&err.to_string(), 320))
                );
                let _ = self
                    .control_bot
                    .send(ControlTopic::Alerts, Some(&origin), &err_html, None)
                    .await;
            }
            return;
        }

        // Dispatch ONLY to active userbot:silent / userbot:active scripts explicitly whitelisted in this chat/topic
        let scripts = match self
            .db
            .list_active_scripts_for_scope_and_runner(msg.chat_id, msg.thread_id, "userbot:*")
            .await
        {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(error = %err, "Failed querying active userbot scripts for message scope");
                return;
            }
        };

        for script in scripts {
            // Elevated safeguard #4: Anti-Loop Protection for userbot:active (never trigger on owner's own outgoing msgs)
            if script.runner == "userbot:active" && msg.outgoing {
                continue;
            }

            if let Some(ref pattern) = script.match_regex {
                match Regex::new(pattern) {
                    Ok(re) if !re.is_match(&msg.text) => continue,
                    Err(err) => {
                        tracing::warn!(script_id = script.id, error = %err, "Invalid script regex");
                        continue;
                    }
                    _ => {}
                }
            }

            let runner = self.clone();
            let msg_clone = msg.clone();
            let trigger_scope = ScriptScope {
                chat_id: msg.chat_id,
                thread_id: if msg.thread_id > 0 {
                    Some(msg.thread_id)
                } else {
                    None
                },
            };
            tokio::spawn(async move {
                if let Err(err) = runner
                    .execute_and_record_in_scope(
                        &script,
                        EntryPoint::OnMessage,
                        "on_message",
                        Some(msg_clone),
                        false,
                        Some(trigger_scope),
                    )
                    .await
                {
                    tracing::warn!(script_id = script.id, error = %err, "onMessage dispatch failed");
                }
            });
        }
    }
}

#[async_trait]
impl WorkerEventSink for Runner {
    async fn on_worker_message(&self, alias: &str, msg: TgMessage) {
        if msg.is_forwarded || is_branded_bot_message(&msg.text) {
            return;
        }
        let runner_key = format!("bot:{alias}");
        let scripts = match self
            .db
            .list_active_scripts_for_scope_and_runner(msg.chat_id, msg.thread_id, &runner_key)
            .await
        {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(alias, error = %err, "Failed querying worker bot scripts");
                return;
            }
        };
        let trigger_scope = ScriptScope {
            chat_id: msg.chat_id,
            thread_id: if msg.thread_id > 0 {
                Some(msg.thread_id)
            } else {
                None
            },
        };
        for script in scripts {
            if let Some(ref pattern) = script.match_regex {
                match Regex::new(pattern) {
                    Ok(re) if !re.is_match(&msg.text) => continue,
                    Err(_) => continue,
                    _ => {}
                }
            }
            if let Err(err) = self
                .execute_and_record_in_scope(
                    &script,
                    EntryPoint::OnMessage,
                    "worker_message",
                    Some(msg.clone()),
                    false,
                    Some(trigger_scope.clone()),
                )
                .await
            {
                tracing::warn!(script_id = script.id, alias, error = %err, "Worker onMessage failed");
            }
        }
    }

    async fn on_worker_callback(&self, alias: &str, cb: BotCallbackQuery) {
        let Some(ref msg) = cb.message else {
            return;
        };
        let chat_id = msg.chat.id;
        let thread_id = msg.message_thread_id;
        let runner_key = format!("bot:{alias}");
        let scripts = match self
            .db
            .list_active_scripts_for_scope_and_runner(chat_id, thread_id.unwrap_or(0), &runner_key)
            .await
        {
            Ok(s) => s,
            Err(_) => return,
        };
        let Some(wg) = self.worker_pool.get_gateway(alias).await else {
            return;
        };
        wg.answer_callback(&cb.id, None).await;
        let payload = CallbackContextPayload {
            id: cb.id,
            data: cb.data.unwrap_or_default(),
            user_id: cb.from.id,
            user_name: cb.from.display_name(),
            username: cb.from.username,
            msg_id: Some(msg.message_id),
            chat_id,
            thread_id,
        };
        let scope = ScriptScope { chat_id, thread_id };
        let limits = self.sandbox_limits(self.config.script_hook_timeout_secs);
        for script in scripts {
            if !script.code.contains("onCallback") {
                continue;
            }
            let as_trait: Arc<dyn TgGateway> = wg.clone();
            let _ = execute_script_v2(
                &script,
                EntryPoint::OnCallback,
                None,
                false,
                limits.clone(),
                self.db.clone(),
                as_trait,
                self.llm.clone(),
                Some(scope.clone()),
                SandboxRuntimeExtras {
                    control_bot: Some(self.control_bot.clone()),
                    worker_gateway: Some(wg.clone()),
                    shadow_mode_override: None,
                    callback: Some(payload.clone()),
                },
            )
            .await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::NewScript;
    use crate::tg::MockTgGateway;

    #[tokio::test]
    async fn circuit_breaker_auto_pauses_and_posts_concise_error_to_group() {
        let cfg = Config::test_default();
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        // Unreachable LLM endpoint ensures graceful error reporting even if diagnosis fails
        let llm = LlmClient::new(
            "openai",
            "gpt-4o-mini".into(),
            "k".into(),
            Some("http://127.0.0.1:1".into()),
            false,
        )
        .unwrap();
        let (tx, _rx) = watch::channel(None);
        let runner = Runner::new(cfg, db.clone(), tg.clone(), llm, tx, Instant::now());

        let script = db
            .create_script(&NewScript {
                name: "flaky".into(),
                description: "always throws".into(),
                prompt: "throw".into(),
                code: "async function run(ctx) { throw new Error('boom'); }".into(),
                chat_id: -1001,
                thread_id: Some(77),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec![],
                max_writes_per_run: 1,
            })
            .await
            .unwrap();
        let script = runner.approve_script(script.id).await.unwrap();

        for _ in 0..CIRCUIT_BREAKER_THRESHOLD {
            let res = runner
                .execute_and_record(&script, EntryPoint::Run, "manual", None, false)
                .await
                .unwrap();
            assert!(!res.ok);
        }

        let updated = db.get_script(script.id).await.unwrap().unwrap();
        assert_eq!(updated.status, "errored");
        assert_eq!(updated.consecutive_errors, CIRCUIT_BREAKER_THRESHOLD);
        // v2 invariant: zero error messages posted directly in the group; all alerts routed to Control Bot -> Alerts
        assert!(
            tg.state.lock().await.sent_actions.is_empty(),
            "crash alerts must NEVER be posted directly into public groups"
        );
        let ctrl_msgs = runner.control_bot.sent_log.lock().await.clone();
        assert_eq!(ctrl_msgs.len(), (CIRCUIT_BREAKER_THRESHOLD * 2) as usize);
        assert!(ctrl_msgs.iter().all(|m| m.topic == ControlTopic::Alerts));
        assert!(ctrl_msgs[0].html.contains("diagnosing"));
        assert!(ctrl_msgs.last().unwrap().html.contains("Auto-paused"));
        assert_eq!(db.list_error_logs(10).await.unwrap().len(), 5);
    }

    #[tokio::test]
    async fn strict_command_explicit_name_and_control_bot_fix_callback() {
        let cfg = Config::test_default();
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let llm = LlmClient::new("gemini", "gemini-2.5-flash".into(), "k".into(), None, false).unwrap();
        let (tx, _rx) = watch::channel(None);
        let runner = Runner::new(cfg, db.clone(), tg.clone(), llm, tx, Instant::now());
        runner.control_bot.set_owner_if_unset(42).await;

        let script = db
            .create_script(&NewScript {
                name: "score-bot".into(),
                description: "tracks scores".into(),
                prompt: "track".into(),
                code: "async function run(ctx) { throw new Error('broken'); }".into(),
                chat_id: -100555,
                thread_id: Some(16),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec![],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();

        // 1. Mid-sentence mention of `.script` must be ignored completely
        let mid_msg = TgMessage {
            id: 899,
            chat_id: -100555,
            thread_id: 16,
            sender_id: Some(42),
            sender_name: "Owner".into(),
            sender_username: Some("owner".into()),
            sender_is_bot: false,
            text: "hey try .script pause score-bot later".into(),
            date_unix: 1_700_000_009,
            outgoing: true,
            is_forwarded: false,
            reply_to_msg_id: None,
            reactions: vec![],
        };
        runner.handle_incoming_message(mid_msg, 42).await;
        assert!(runner.control_bot.sent_log.lock().await.is_empty());

        // 2. Omitting `<name>` on `.script pause` must reject and list valid script names in Control Bot (0 group replies)
        let missing_name_msg = TgMessage {
            id: 900,
            chat_id: -100555,
            thread_id: 16,
            sender_id: Some(42),
            sender_name: "Owner".into(),
            sender_username: Some("owner".into()),
            sender_is_bot: false,
            text: ".script pause".into(),
            date_unix: 1_700_000_010,
            outgoing: true,
            is_forwarded: false,
            reply_to_msg_id: None,
            reactions: vec![],
        };
        runner.handle_incoming_message(missing_name_msg, 42).await;
        assert!(tg.state.lock().await.sent_actions.is_empty());
        let sent = runner.control_bot.sent_log.lock().await.clone();
        assert_eq!(sent.len(), 1);
        assert!(sent[0].html.contains("score-bot"));
        assert!(sent[0].html.contains("Explicit script"));

        // 3. Control Bot inline button callback `fix:apply:<id>` applies fix and bumps version to v2
        let fp = db
            .create_fix_proposal(&crate::db::NewFixProposal {
                script_id: script.id,
                run_id: None,
                from_version: 1,
                chat_id: -100555,
                thread_id: Some(16),
                error_summary: "Error: broken".into(),
                diagnosis_text: "Always threw".into(),
                fix_summary: "Return cleanly instead of throwing".into(),
                proposed_code: "async function run(ctx) { log.info('fixed'); }".into(),
                proposed_capabilities: vec![],
                steering_history_json: "[]".into(),
            })
            .await
            .unwrap();

        let cb_update = crate::tg::bot_api::BotUpdate {
            update_id: 1,
            message: None,
            callback_query: Some(crate::tg::bot_api::BotCallbackQuery {
                id: "cb-1".into(),
                from: crate::tg::bot_api::BotUser {
                    id: 42,
                    is_bot: false,
                    first_name: "Owner".into(),
                    last_name: None,
                    username: Some("owner".into()),
                },
                message: None,
                data: Some(format!("fix:apply:{}", fp.id)),
            }),
        };
        crate::commands::handle_control_bot_update(&runner, cb_update).await;

        let updated = db.get_script(script.id).await.unwrap().unwrap();
        assert_eq!(updated.version, 2);
        assert!(runner
            .control_bot
            .sent_log
            .lock()
            .await
            .last()
            .unwrap()
            .html
            .contains("v2"));
    }

    #[tokio::test]
    async fn group_command_never_replies_in_group_and_routes_to_control_bot() {
        let cfg = Config::test_default();
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let llm = LlmClient::new("gemini", "gemini-2.5-flash".into(), "k".into(), None, false).unwrap();
        let (tx, _rx) = watch::channel(None);
        let runner = Runner::new(cfg, db.clone(), tg.clone(), llm, tx, Instant::now());

        // Non-owner sending .help in a group must be completely ignored
        let stranger_msg = TgMessage {
            id: 50,
            chat_id: -100999,
            thread_id: 12,
            sender_id: Some(777),
            sender_name: "Stranger".into(),
            sender_username: None,
            sender_is_bot: false,
            text: ".help".into(),
            date_unix: 1_700_000_000,
            outgoing: false,
            is_forwarded: false,
            reply_to_msg_id: None,
            reactions: vec![],
        };
        runner.handle_incoming_message(stranger_msg, 42).await;
        assert!(tg.state.lock().await.sent_actions.is_empty());
        assert!(runner.control_bot.sent_log.lock().await.is_empty());

        // Owner sending .help in group/topic: ZERO replies in group; routed to Control Bot -> Ask & Q&A with origin link
        let owner_msg = TgMessage {
            id: 51,
            chat_id: -100999,
            thread_id: 12,
            sender_id: Some(42),
            sender_name: "Owner".into(),
            sender_username: Some("owner".into()),
            sender_is_bot: false,
            text: ".help".into(),
            date_unix: 1_700_000_005,
            outgoing: true,
            is_forwarded: false,
            reply_to_msg_id: None,
            reactions: vec![],
        };
        runner.handle_incoming_message(owner_msg, 42).await;
        assert!(
            tg.state.lock().await.sent_actions.is_empty(),
            "Userbot Controller must NEVER reply directly in-chat"
        );
        let ctrl = runner.control_bot.sent_log.lock().await.clone();
        assert_eq!(ctrl.len(), 1);
        assert_eq!(ctrl[0].topic, ControlTopic::Ask);
        assert!(ctrl[0].has_buttons);
        assert!(ctrl[0].html.contains(".script new"));
        assert!(ctrl[0].html.contains("t.me/c/999/12/51"));
    }

    #[tokio::test]
    async fn userbot_active_anti_loop_and_shadow_mode_diversion() {
        let cfg = Config::test_default();
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let llm = LlmClient::new("gemini", "gemini-2.5-flash".into(), "k".into(), None, false).unwrap();
        let (tx, _rx) = watch::channel(None);
        let runner = Runner::new(cfg, db.clone(), tg.clone(), llm, tx, Instant::now());

        let script = db
            .create_script(&NewScript {
                name: "active-shadow-test".into(),
                description: "posts reply".into(),
                prompt: "reply".into(),
                code: "async function onMessage(ctx) { await tg.sendMessage('hello ' + ctx.message.text); }".into(),
                chat_id: -100444,
                thread_id: Some(7),
                trigger_kind: "on_message".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["send_message".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();
        let _ = db
            .set_script_runner(script.id, "userbot:active", true, true)
            .await
            .unwrap();
        let _ = runner.approve_script(script.id).await.unwrap();

        // 1. Anti-loop: owner's outgoing message must NOT trigger userbot:active
        runner
            .handle_incoming_message(
                TgMessage {
                    id: 100,
                    chat_id: -100444,
                    thread_id: 7,
                    sender_id: Some(42),
                    sender_name: "Owner".into(),
                    sender_username: None,
                    sender_is_bot: false,
                    text: "my own message".into(),
                    date_unix: 1_700_000_000,
                    outgoing: true,
                    is_forwarded: false,
                    reply_to_msg_id: None,
                    reactions: vec![],
                },
                42,
            )
            .await;
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        assert!(db.list_shadow_outputs(Some(script.id), 10).await.unwrap().is_empty());

        // 2. Incoming message triggers script in Shadow Mode: 0 public messages, diverted to shadow_outputs + Control Bot Shadow topic!
        runner
            .handle_incoming_message(
                TgMessage {
                    id: 101,
                    chat_id: -100444,
                    thread_id: 7,
                    sender_id: Some(99),
                    sender_name: "Friend".into(),
                    sender_username: None,
                    sender_is_bot: false,
                    text: "ping".into(),
                    date_unix: 1_700_000_005,
                    outgoing: false,
                    is_forwarded: false,
                    reply_to_msg_id: None,
                    reactions: vec![],
                },
                42,
            )
            .await;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;

        assert!(
            tg.state.lock().await.sent_actions.is_empty(),
            "shadow mode must NEVER send public messages"
        );
        let shadows = db.list_shadow_outputs(Some(script.id), 10).await.unwrap();
        assert_eq!(shadows.len(), 1);
        assert!(shadows[0].payload_json.contains("hello ping"));
        let ctrl = runner.control_bot.sent_log.lock().await.clone();
        assert!(ctrl.iter().any(|m| m.topic == ControlTopic::Shadow && m.html.contains("hello ping")));
    }

    #[tokio::test]
    async fn forwarded_messages_are_ignored_for_both_commands_and_scripts() {
        let cfg = Config::test_default();
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let llm = LlmClient::new("gemini", "gemini-2.5-flash".into(), "k".into(), None, false).unwrap();
        let (tx, _rx) = watch::channel(None);
        let runner = Runner::new(cfg, db.clone(), tg.clone(), llm, tx, Instant::now());

        let script = db
            .create_script(&NewScript {
                name: "echo-hook".into(),
                description: "reacts to non-forwarded messages".into(),
                prompt: "react".into(),
                code: "async function onMessage(ctx) { await tg.react(ctx.message.id, '🔥'); }".into(),
                chat_id: -100777,
                thread_id: Some(16),
                trigger_kind: "on_message".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["react".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();
        let _ = runner.approve_script(script.id).await.unwrap();

        // Forwarded owner command must be ignored
        let fwd_cmd = TgMessage {
            id: 601,
            chat_id: -100777,
            thread_id: 16,
            sender_id: Some(42),
            sender_name: "Owner".into(),
            sender_username: Some("owner".into()),
            sender_is_bot: false,
            text: ".help".into(),
            date_unix: 1_700_000_020,
            outgoing: true,
            is_forwarded: true,
            reply_to_msg_id: None,
            reactions: vec![],
        };
        runner.handle_incoming_message(fwd_cmd, 42).await;

        // Forwarded regular message must NOT trigger active on_message scripts
        let fwd_msg = TgMessage {
            id: 602,
            chat_id: -100777,
            thread_id: 16,
            sender_id: Some(888),
            sender_name: "Friend".into(),
            sender_username: Some("friend".into()),
            sender_is_bot: false,
            text: "#Countryle 1767\nGuessed in 3 tries.".into(),
            date_unix: 1_700_000_025,
            outgoing: false,
            is_forwarded: true,
            reply_to_msg_id: None,
            reactions: vec![],
        };
        runner.handle_incoming_message(fwd_msg, 42).await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        assert!(
            tg.state.lock().await.sent_actions.is_empty(),
            "forwarded messages must not trigger commands or scripts"
        );
        assert!(db.list_script_runs(script.id, 10).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn shared_sandbox_script_runs_and_shares_db_across_two_channels() {
        let cfg = Config::test_default();
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let llm =
            LlmClient::new("gemini", "gemini-2.5-flash".into(), "k".into(), None, false).unwrap();
        let (tx, _rx) = watch::channel(None);
        let runner = Runner::new(cfg.clone(), db.clone(), tg.clone(), llm, tx, Instant::now());

        let code = r#"
        async function onMessage(ctx) {
            await db.exec("CREATE TABLE IF NOT EXISTS hits (chat_id INTEGER, text TEXT)");
            await db.exec("INSERT INTO hits (chat_id, text) VALUES (?, ?)", [ctx.chat_id, ctx.message.text]);
            const row = await db.queryOne("SELECT COUNT(*) AS n FROM hits");
            await tg.sendMessage("Count=" + row.n + " in " + ctx.chat_id);
        }
        "#;

        let script = db
            .create_script(&NewScript {
                name: "shared-counter".into(),
                description: "counts across shared channels".into(),
                prompt: "count".into(),
                code: code.into(),
                chat_id: -100111,
                thread_id: Some(16),
                trigger_kind: "on_message".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["db_storage".into(), "send_message".into()],
                max_writes_per_run: 2,
            })
            .await
            .unwrap();
        let _ = crate::sandbox::db::SandboxDb::reset_script_db(&cfg.sandbox_db_dir, script.id);
        let _ = runner.approve_script(script.id).await.unwrap();

        // Attach Channel B (-100222:42) in shared-sandbox mode
        let _ = db
            .add_script_scope(script.id, -100222, Some(42))
            .await
            .unwrap();

        // Trigger in Channel A
        runner
            .handle_incoming_message(
                TgMessage {
                    id: 10,
                    chat_id: -100111,
                    thread_id: 16,
                    sender_id: Some(100),
                    sender_name: "Alice".into(),
                    sender_username: None,
                    sender_is_bot: false,
                    text: "hello A".into(),
                    date_unix: 1_700_000_100,
                    outgoing: false,
                    is_forwarded: false,
                    reply_to_msg_id: None,
                    reactions: vec![],
                },
                42,
            )
            .await;
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;

        // Trigger in Channel B
        runner
            .handle_incoming_message(
                TgMessage {
                    id: 20,
                    chat_id: -100222,
                    thread_id: 42,
                    sender_id: Some(200),
                    sender_name: "Bob".into(),
                    sender_username: None,
                    sender_is_bot: false,
                    text: "hello B".into(),
                    date_unix: 1_700_000_110,
                    outgoing: false,
                    is_forwarded: false,
                    reply_to_msg_id: None,
                    reactions: vec![],
                },
                42,
            )
            .await;
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;

        let actions = tg.state.lock().await.sent_actions.clone();
        assert_eq!(actions.len(), 2, "expected 1 reply per channel: {actions:?}");
        assert_eq!(actions[0].chat_id, -100111);
        assert_eq!(actions[0].thread_id, Some(16));
        assert!(actions[0].payload.contains("Count=1 in -100111"));
        assert_eq!(actions[1].chat_id, -100222);
        assert_eq!(actions[1].thread_id, Some(42));
        assert!(actions[1].payload.contains("Count=2 in -100222"));

        let _ = crate::sandbox::db::SandboxDb::reset_script_db(&cfg.sandbox_db_dir, script.id);
    }
}
