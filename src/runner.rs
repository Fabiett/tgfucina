use crate::config::Config;
use crate::db::{Db, NewErrorLog, NewScriptRun, ScriptRow};
use crate::format::{escape_html, truncate_chars};
use crate::generator::{next_cron_occurrence, normalize_and_validate_cron};
use crate::llm::LlmClient;
use crate::sandbox::capabilities::parse_capabilities;
use crate::sandbox::{execute_script, validate_script, EntryPoint, ExecutionResult, SandboxLimits};
use crate::tg::{TgGateway, TgMessage};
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
    /// updates error counters / circuit breaker, and logs explicit in-script LLM usage.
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

        let limits = SandboxLimits {
            memory_limit_bytes: self.config.script_memory_limit_bytes(),
            timeout: Duration::from_secs(timeout_secs),
            max_writes: self.config.script_max_writes_per_run,
            daily_llm_call_limit: self.config.script_daily_llm_call_limit,
        };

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

        let _ = self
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
            .await;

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

                if consecutive >= CIRCUIT_BREAKER_THRESHOLD {
                    let _ = self.db.set_script_status(script.id, "errored").await;
                    tracing::warn!(
                        script_id = script.id,
                        consecutive,
                        "Circuit breaker tripped; script auto-paused"
                    );
                    let alert = format!(
                        "⚠️ <b>Circuit breaker tripped for script #{} ({})</b>\n\
                        Failed {consecutive} consecutive times and was auto-paused.\n\
                        Last error: <code>{}</code>\n\
                        Inspect with <code>.logs {}</code> or in the web dashboard.",
                        script.id,
                        escape_html(&script.name),
                        escape_html(&truncate_chars(&err_text, 300)),
                        script.id
                    );
                    let _ = self.tg.send_saved_message(&alert).await;
                }
            }
        }

        Ok(result)
    }

    /// Routes an incoming MTProto message to either Saved Messages commands or matching `onMessage` hooks.
    pub async fn handle_incoming_message(self: &Arc<Self>, msg: TgMessage, self_user_id: i64) {
        let is_saved_messages = msg.chat_id == self_user_id && msg.outgoing;
        let is_admin_dm = msg
            .sender_id
            .is_some_and(|sid| self.config.is_admin(sid) && msg.chat_id == sid);

        if (is_saved_messages || is_admin_dm) && msg.text.trim().starts_with('.') {
            if let Err(err) = crate::commands::handle_command(self, &msg).await {
                tracing::warn!(error = %err, "Failed handling Saved Messages command");
                let _ = self
                    .tg
                    .send_saved_message(&format!(
                        "❌ Command error: <code>{}</code>",
                        escape_html(&err.to_string())
                    ))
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
    async fn circuit_breaker_auto_pauses_after_five_failures() {
        let cfg = Config::test_default();
        let db = Db::connect("sqlite::memory:").await.unwrap();
        let tg = Arc::new(MockTgGateway::new());
        let llm = LlmClient::new("gemini", "gemini-2.5-flash".into(), "k".into(), None, false).unwrap();
        let (tx, _rx) = watch::channel(None);
        let runner = Runner::new(cfg, db.clone(), tg.clone(), llm, tx, Instant::now());

        let script = db
            .create_script(&NewScript {
                name: "flaky".into(),
                description: "always throws".into(),
                prompt: "throw".into(),
                code: "async function run(ctx) { throw new Error('boom'); }".into(),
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
        assert!(!tg.state.lock().await.saved_messages.is_empty());
        assert_eq!(db.list_error_logs(10).await.unwrap().len(), 5);
    }
}
