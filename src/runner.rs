use crate::config::Config;
use crate::db::{Db, NewErrorLog, NewScriptRun, ScriptRow};
use crate::format::{escape_html, is_branded_bot_message, truncate_chars};
use crate::generator::{
    diagnose_error_and_propose_fix, next_cron_occurrence, normalize_and_validate_cron,
};
use crate::llm::LlmClient;
use crate::sandbox::capabilities::parse_capabilities;
use crate::sandbox::{execute_script, validate_script, EntryPoint, ExecutionResult, SandboxLimits};
use crate::tg::{ScriptScope, SendOpts, TgGateway, TgMessage};
use anyhow::{Context, Result};
use regex::Regex;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{watch, Semaphore};

pub const CIRCUIT_BREAKER_THRESHOLD: i64 = 5;

pub struct Runner {
    pub config: Config,
    pub db: Db,
    pub tg: Arc<dyn TgGateway>,
    pub llm: LlmClient,
    pub concurrency: Arc<Semaphore>,
    pub shutdown_tx: watch::Sender<Option<String>>,
    pub started_at: Instant,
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
        let concurrency = Arc::new(Semaphore::new(config.script_max_concurrent.max(1)));
        Arc::new(Self {
            config,
            db,
            tg,
            llm,
            concurrency,
            shutdown_tx,
            started_at,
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

        let _ = parse_capabilities(&script.capabilities())?;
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

    /// Executes a script inside the QuickJS sandbox, records audit telemetry in `script_runs`,
    /// updates error counters / circuit breaker, and on live errors diagnoses via LLM and
    /// posts a concise expandable Error + Fix Proposal card into the script's chat/topic.
    pub async fn execute_and_record(
        &self,
        script: &ScriptRow,
        entry: EntryPoint,
        trigger_source: &str,
        incoming_msg: Option<TgMessage>,
        dry_run: bool,
    ) -> Result<ExecutionResult> {
        let _permit = self
            .concurrency
            .clone()
            .acquire_owned()
            .await
            .context("Execution concurrency semaphore closed")?;

        let timeout_secs = match entry {
            EntryPoint::OnMessage => self.config.script_hook_timeout_secs,
            EntryPoint::OnSchedule | EntryPoint::Run => self.config.script_job_timeout_secs,
        };

        let limits = self.sandbox_limits(timeout_secs);

        let result = execute_script(
            script,
            entry,
            incoming_msg,
            dry_run,
            limits,
            self.db.clone(),
            self.tg.clone(),
            self.llm.clone(),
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
                        chat_id: Some(script.chat_id),
                        message: truncate_chars(&err_text, 600),
                    })
                    .await;

                let paused_by_breaker = consecutive >= CIRCUIT_BREAKER_THRESHOLD;
                if paused_by_breaker {
                    let _ = self.db.set_script_status(script.id, "errored").await;
                    tracing::warn!(
                        script_id = script.id,
                        consecutive,
                        "Circuit breaker tripped; script auto-paused"
                    );
                }

                // Diagnose via LLM and post concise expandable Error + Fix Proposal into the target group/topic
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

                let scope = ScriptScope {
                    chat_id: script.chat_id,
                    thread_id: script.thread_id,
                };
                match self
                    .tg
                    .send_message(
                        &scope,
                        &card,
                        SendOpts {
                            parse_mode: Some("html".into()),
                            reply_to: None,
                            silent: true,
                            script_label: None,
                            script_id: None,
                        },
                    )
                    .await
                {
                    Ok(msg_id) => {
                        if let Some(ref fp) = fix_proposal {
                            let _ = self
                                .db
                                .set_fix_proposal_bot_msg(fp.id, msg_id as i64)
                                .await;
                        }
                    }
                    Err(send_err) => {
                        tracing::warn!(
                            script_id = script.id,
                            error = %send_err,
                            "Failed posting error card to group; falling back to Saved Messages"
                        );
                        if let Ok(msg_id) = self.tg.send_saved_message(&card).await {
                            if let Some(ref fp) = fix_proposal {
                                let _ = self
                                    .db
                                    .set_fix_proposal_bot_msg(fp.id, msg_id as i64)
                                    .await;
                            }
                        }
                    }
                }
            }
        }

        Ok(result)
    }

    /// Routes an incoming MTProto message to either owner dot-commands (in Saved Messages,
    /// DMs, Groups, or Forum Topics) or matching `onMessage` hooks.
    pub async fn handle_incoming_message(self: &Arc<Self>, msg: TgMessage, self_user_id: i64) {
        // Never self-trigger on tgfucina's own branded messages
        if is_branded_bot_message(&msg.text) {
            return;
        }

        let is_owner = msg.outgoing;
        let is_admin_dm = msg
            .sender_id
            .is_some_and(|sid| self.config.is_admin(sid) && msg.chat_id == sid);

        if (is_owner || is_admin_dm) && crate::commands::is_known_command(&msg.text) {
            // Always fetch the replied-to message (if any) so commands & LLM have full context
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
                let err_html = format!(
                    "❌ <code>{}</code>",
                    escape_html(&truncate_chars(&err.to_string(), 320))
                );
                let _ = crate::commands::send_context_reply(self, &msg, self_user_id, &err_html)
                    .await;
            }
            return;
        }

        let scripts = match self
            .db
            .list_active_scripts_for_scope(msg.chat_id, msg.thread_id)
            .await
        {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(error = %err, "Failed querying active scripts for message scope");
                return;
            }
        };

        for script in scripts {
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
            tokio::spawn(async move {
                if let Err(err) = runner
                    .execute_and_record(
                        &script,
                        EntryPoint::OnMessage,
                        "on_message",
                        Some(msg_clone),
                        false,
                    )
                    .await
                {
                    tracing::warn!(script_id = script.id, error = %err, "onMessage dispatch failed");
                }
            });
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
        let actions = tg.state.lock().await.sent_actions.clone();
        assert_eq!(actions.len(), CIRCUIT_BREAKER_THRESHOLD as usize);
        assert_eq!(actions[0].chat_id, -1001);
        assert_eq!(actions[0].thread_id, Some(77));
        assert!(actions[0].payload.contains("⚒️ <b>tgfucina</b>"));
        assert!(actions[0].payload.contains("<blockquote expandable>"));
        assert!(actions
            .last()
            .unwrap()
            .payload
            .contains("Auto-paused"));
        assert_eq!(db.list_error_logs(10).await.unwrap().len(), 5);
    }

    #[tokio::test]
    async fn group_command_replies_separately_in_same_context_and_ignores_non_owners() {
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
            reply_to_msg_id: None,
            reactions: vec![],
        };
        runner.handle_incoming_message(stranger_msg, 42).await;
        assert!(tg.state.lock().await.sent_actions.is_empty());

        // Owner sending .help in group/topic gets a separate stamped reply in the SAME chat & topic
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
            reply_to_msg_id: None,
            reactions: vec![],
        };
        runner.handle_incoming_message(owner_msg, 42).await;
        let actions = tg.state.lock().await.sent_actions.clone();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].kind, "send_message");
        assert_eq!(actions[0].chat_id, -100999);
        assert_eq!(actions[0].thread_id, Some(12));
        assert!(actions[0].payload.contains("⚒️ <b>tgfucina</b>"));
        assert!(actions[0].payload.contains(".new"));
    }
}
