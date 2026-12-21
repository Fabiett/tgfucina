use crate::db::{BuildTraceRow, FixProposalRow, ProposalRow, ScriptRow};
use crate::format::{escape_html, is_branded_bot_message, truncate_chars};
use crate::generator::{
    accept_and_apply_fix_proposal, ask_about_scripts, create_script_proposal, implement_proposal,
    revise_existing_script, self_check_script_on_message, steer_fix_proposal,
    steer_script_proposal, AskResult, SelfCheckResult,
};
use crate::harness::HarnessReport;
use crate::runner::Runner;
use crate::sandbox::capabilities::{capability_warnings, parse_capabilities};
use crate::sandbox::db::SandboxDb;
use crate::sandbox::{EntryPoint, ExecutionResult};
use crate::tg::{HistoryQuery, ScriptScope, SendOpts, TgMessage};
use anyhow::{bail, Result};
use std::sync::Arc;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Returns true only for known `tgfucina` dot-commands so normal human messages
/// like `...` or `.gitignore` in groups are never intercepted.
pub fn is_known_command(text: &str) -> bool {
    let cmd = text
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_lowercase();
    matches!(
        cmd.as_str(),
        ".help"
            | ".start"
            | ".status"
            | ".chats"
            | ".topics"
            | ".new"
            | ".propose"
            | ".ok"
            | ".confirm"
            | ".steer"
            | ".no"
            | ".deny"
            | ".revise"
            | ".scripts"
            | ".list"
            | ".show"
            | ".dryrun"
            | ".run"
            | ".check"
            | ".ask"
            | ".q"
            | ".approve"
            | ".pause"
            | ".resume"
            | ".delete"
            | ".fix"
            | ".steerfix"
            | ".dismiss"
            | ".versions"
            | ".rollback"
            | ".logs"
            | ".trace"
            | ".traces"
            | ".errors"
            | ".restart"
    )
}

/// Sends a startup notification to Saved Messages.
pub async fn notify_online(runner: &Arc<Runner>) {
    let scripts = runner.db.list_scripts().await.unwrap_or_default();
    let active = scripts.iter().filter(|s| s.status == "active").count();
    let drafts = scripts.iter().filter(|s| s.status == "draft").count();
    let url_line = runner
        .config
        .dashboard_public_url
        .as_deref()
        .map(|u| format!("\n🌐 Dashboard: {}", escape_html(u)))
        .unwrap_or_default();

    let body = format!(
        "🟢 <b>v{VERSION} online</b>\n\
        • Scripts: <b>{active}</b> active, <b>{drafts}</b> draft\n\
        • LLM: <code>{}/{}</code>{}\n\
        Use <code>.new &lt;idea&gt;</code> in any group/topic or <code>.help</code>.",
        escape_html(runner.llm.provider_name()),
        escape_html(runner.llm.model_name()),
        url_line
    );
    if let Err(err) = runner.tg.send_saved_message(&body).await {
        tracing::warn!(error = %err, "Failed to send online notice to Saved Messages");
    }
}

/// Sends a bounded graceful-shutdown notification to Saved Messages (5s timeout).
pub async fn notify_offline(runner: &Arc<Runner>, reason: &str) {
    let uptime = runner.started_at.elapsed().as_secs();
    let body = format!(
        "🔴 <b>v{VERSION} going offline</b>\n\
        • Reason: <code>{}</code>\n\
        • Uptime: <b>{}s</b>",
        escape_html(reason),
        uptime
    );
    let _ = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        runner.tg.send_saved_message(&body),
    )
    .await;
}

/// Always sends the bot's reply as a SEPARATE stamped message in the SAME chat/topic
/// replying to the invoking command message.
pub async fn send_context_reply(
    runner: &Arc<Runner>,
    invoking_msg: &TgMessage,
    self_user_id: i64,
    html_body: &str,
) -> Result<i32> {
    if invoking_msg.chat_id == self_user_id {
        return runner.tg.send_saved_message(html_body).await;
    }
    let scope = ScriptScope {
        chat_id: invoking_msg.chat_id,
        thread_id: if invoking_msg.thread_id > 0 {
            Some(invoking_msg.thread_id)
        } else {
            None
        },
    };
    runner
        .tg
        .send_message(
            &scope,
            html_body,
            SendOpts {
                parse_mode: Some("html".into()),
                reply_to: Some(invoking_msg.id),
                silent: false,
                script_label: None,
                script_id: None,
            },
        )
        .await
}

/// Edits a previously sent `tgfucina` message in place (in Saved Messages, DM, Group, or Topic).
pub async fn edit_context_reply(
    runner: &Arc<Runner>,
    invoking_msg: &TgMessage,
    self_user_id: i64,
    bot_msg_id: i32,
    html_body: &str,
) -> Result<()> {
    if invoking_msg.chat_id == self_user_id {
        return runner.tg.edit_saved_message(bot_msg_id, html_body).await;
    }
    let scope = ScriptScope {
        chat_id: invoking_msg.chat_id,
        thread_id: if invoking_msg.thread_id > 0 {
            Some(invoking_msg.thread_id)
        } else {
            None
        },
    };
    runner
        .tg
        .edit_message(
            &scope,
            bot_msg_id,
            html_body,
            SendOpts {
                parse_mode: Some("html".into()),
                reply_to: None,
                silent: false,
                script_label: None,
                script_id: None,
            },
        )
        .await
}

/// Sends an instant `⏳ ...` status message immediately upon command invocation and edits
/// that exact message in place once the LLM/harness task finishes (or fails).
struct ProgressMessage {
    invoking_msg: TgMessage,
    self_user_id: i64,
    bot_msg_id: Option<i32>,
}

impl ProgressMessage {
    async fn start(
        runner: &Arc<Runner>,
        invoking_msg: &TgMessage,
        self_user_id: i64,
        status_html: &str,
    ) -> Self {
        let bot_msg_id = match send_context_reply(runner, invoking_msg, self_user_id, status_html).await
        {
            Ok(id) if id > 0 => Some(id),
            Ok(_) => None,
            Err(err) => {
                tracing::warn!(error = %err, "Failed sending instant progress message");
                None
            }
        };
        Self {
            invoking_msg: invoking_msg.clone(),
            self_user_id,
            bot_msg_id,
        }
    }

    async fn finish(&self, runner: &Arc<Runner>, final_html: &str) -> Result<i32> {
        if let Some(mid) = self.bot_msg_id {
            match edit_context_reply(runner, &self.invoking_msg, self.self_user_id, mid, final_html)
                .await
            {
                Ok(()) => return Ok(mid),
                Err(err) => {
                    tracing::warn!(
                        msg_id = mid,
                        error = %err,
                        "Failed editing progress message in place; falling back to new message"
                    );
                }
            }
        }
        send_context_reply(runner, &self.invoking_msg, self.self_user_id, final_html).await
    }

    async fn finish_error(&self, runner: &Arc<Runner>, err: &anyhow::Error) {
        tracing::warn!(
            error = %err,
            chat_id = self.invoking_msg.chat_id,
            "Failed handling command (updating progress message)"
        );
        let err_html = format!(
            "❌ <code>{}</code>",
            escape_html(&truncate_chars(&err.to_string(), 320))
        );
        let _ = self.finish(runner, &err_html).await;
    }
}

/// Parses and executes a dot-command from Saved Messages, DMs, Groups, or Forum Topics.
pub async fn handle_command(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    self_user_id: i64,
    replied_msg: Option<&TgMessage>,
) -> Result<()> {
    let raw = msg.text.trim();
    let mut parts = raw.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("").to_lowercase();
    let args = parts.next().unwrap_or("").trim();

    match cmd.as_str() {
        ".help" | ".start" => {
            let reply = render_help(runner);
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".status" => {
            let reply = render_status(runner).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".chats" => {
            let reply = handle_chats(runner, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".topics" => {
            let reply = handle_topics(runner, msg, self_user_id, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".new" | ".propose" => {
            if args.is_empty() {
                bail!(
                    "Usage: .new <idea> (in a group/topic) or .new <chat_id>[:thread_id] <idea> (in Saved Messages)"
                );
            }
            let progress = ProgressMessage::start(
                runner,
                msg,
                self_user_id,
                "⏳ <b>Drafting proposal...</b> <i>(calling LLM)</i>",
            )
            .await;
            match handle_propose(runner, msg, self_user_id, args, replied_msg).await {
                Ok((proposal, reply)) => {
                    let sent_id = progress.finish(runner, &reply).await?;
                    let _ = runner.db.set_proposal_bot_msg(proposal.id, sent_id as i64).await;
                }
                Err(err) => progress.finish_error(runner, &err).await,
            }
        }
        ".steer" => {
            if args.is_empty() {
                bail!("Usage: .steer [proposal_id] <changes>");
            }
            let progress = ProgressMessage::start(
                runner,
                msg,
                self_user_id,
                "⏳ <b>Steering proposal...</b> <i>(calling LLM)</i>",
            )
            .await;
            match handle_steer(runner, msg, args, replied_msg).await {
                Ok((proposal, reply)) => {
                    let sent_id = progress.finish(runner, &reply).await?;
                    let _ = runner.db.set_proposal_bot_msg(proposal.id, sent_id as i64).await;
                }
                Err(err) => progress.finish_error(runner, &err).await,
            }
        }
        ".ok" | ".confirm" => {
            let progress = ProgressMessage::start(
                runner,
                msg,
                self_user_id,
                "⏳ <b>Building &amp; self-testing script...</b> <i>(synthesizing JS + running harness)</i>",
            )
            .await;
            match handle_confirm_proposal(runner, msg, args).await {
                Ok(reply) => {
                    progress.finish(runner, &reply).await?;
                }
                Err(err) => progress.finish_error(runner, &err).await,
            }
        }
        ".no" | ".deny" => {
            let reply = handle_deny_proposal(runner, msg, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".revise" => {
            if args.is_empty() {
                bail!("Usage: .revise <script_id> <instruction>");
            }
            let progress = ProgressMessage::start(
                runner,
                msg,
                self_user_id,
                "⏳ <b>Revising &amp; self-testing script...</b> <i>(calling LLM + running harness)</i>",
            )
            .await;
            match handle_revise(runner, args, replied_msg).await {
                Ok(reply) => {
                    progress.finish(runner, &reply).await?;
                }
                Err(err) => progress.finish_error(runner, &err).await,
            }
        }
        ".scripts" | ".list" => {
            let reply = render_scripts(runner).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".show" => {
            let reply = handle_show(runner, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".dryrun" => {
            let reply = handle_run_cmd(runner, args, true, replied_msg).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".run" => {
            let reply = handle_run_cmd(runner, args, false, replied_msg).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".check" => {
            if replied_msg.is_none() {
                bail!(
                    "Reply to the message you want to verify, then send: .check [script_id] [optional expected behavior]"
                );
            }
            let progress = ProgressMessage::start(
                runner,
                msg,
                self_user_id,
                "⏳ <b>Self-checking message...</b> <i>(replaying in sandbox + analyzing with LLM)</i>",
            )
            .await;
            match handle_check(runner, msg, args, replied_msg).await {
                Ok((res, reply)) => {
                    let sent_id = progress.finish(runner, &reply).await?;
                    if let Some(ref fp) = res.fix_proposal {
                        let _ = runner
                            .db
                            .set_fix_proposal_bot_msg(fp.id, sent_id as i64)
                            .await;
                    }
                }
                Err(err) => progress.finish_error(runner, &err).await,
            }
        }
        ".ask" | ".q" => {
            if args.is_empty() {
                bail!("Usage: .ask [script_id] <question> (e.g. .ask 1 where can this script run?)");
            }
            let progress = ProgressMessage::start(
                runner,
                msg,
                self_user_id,
                "⏳ <b>Thinking...</b> <i>(inspecting scripts &amp; answering)</i>",
            )
            .await;
            match handle_ask(runner, msg, self_user_id, args, replied_msg).await {
                Ok(reply) => {
                    progress.finish(runner, &reply).await?;
                }
                Err(err) => progress.finish_error(runner, &err).await,
            }
        }
        ".approve" => {
            let reply = handle_approve(runner, msg, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".pause" => {
            let reply = handle_set_status(runner, args, "paused").await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".resume" => {
            let reply = handle_approve(runner, msg, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".delete" => {
            let reply = handle_delete(runner, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".fix" => {
            let progress = ProgressMessage::start(
                runner,
                msg,
                self_user_id,
                "⏳ <b>Applying fix...</b> <i>(testing in self-test harness &amp; versioning)</i>",
            )
            .await;
            match handle_accept_fix(runner, msg, args).await {
                Ok(reply) => {
                    progress.finish(runner, &reply).await?;
                }
                Err(err) => progress.finish_error(runner, &err).await,
            }
        }
        ".steerfix" => {
            if args.is_empty() {
                bail!("Usage: .steerfix [fix_id] <hint>");
            }
            let progress = ProgressMessage::start(
                runner,
                msg,
                self_user_id,
                "⏳ <b>Refining fix proposal...</b> <i>(calling LLM)</i>",
            )
            .await;
            match handle_steer_fix(runner, msg, args).await {
                Ok((fix, reply)) => {
                    let sent_id = progress.finish(runner, &reply).await?;
                    let _ = runner
                        .db
                        .set_fix_proposal_bot_msg(fix.id, sent_id as i64)
                        .await;
                }
                Err(err) => progress.finish_error(runner, &err).await,
            }
        }
        ".dismiss" => {
            let reply = handle_dismiss_fix(runner, msg, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".versions" => {
            let reply = handle_versions(runner, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".rollback" => {
            let reply = handle_rollback(runner, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".logs" => {
            let reply = handle_logs(runner, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".trace" | ".traces" => {
            let reply = handle_traces(runner, args).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".errors" => {
            let reply = handle_errors(runner).await?;
            send_context_reply(runner, msg, self_user_id, &reply).await?;
        }
        ".restart" => {
            runner.request_shutdown("Owner .restart command");
            send_context_reply(runner, msg, self_user_id, "🔄 <b>Restarting tgfucina...</b>")
                .await?;
        }
        _ => {}
    }

    Ok(())
}

fn render_help(runner: &Arc<Runner>) -> String {
    let url = runner
        .config
        .dashboard_public_url
        .as_deref()
        .map(|u| format!("\n🌐 Web Studio: {}", escape_html(u)))
        .unwrap_or_default();

    format!(
        "<b>Commands (Groups, Topics &amp; Saved Messages)</b>\n\
        • <code>.new &lt;idea&gt;</code> — Propose a script in plain language (auto-targets current chat/topic &amp; reads replied-to message)\n\
        • <code>.steer [id] &lt;changes&gt;</code> · <code>.ok [id]</code> · <code>.no [id]</code> — Refine, build+test, or cancel a proposal\n\
        • <code>.approve [id]</code> · <code>.dryrun &lt;id&gt;</code> · <code>.run &lt;id&gt;</code> · <code>.check [id] [expected]</code> — Activate, test, or self-check a replied-to message\n\
        • <code>.ask [id] &lt;question&gt;</code> (or <code>.q</code>) — Ask natural-language questions about scripts (scope, triggers, code, DB)\n\
        • <code>.fix [id]</code> · <code>.steerfix [id] &lt;hint&gt;</code> · <code>.dismiss [id]</code> — Handle runtime error fixes (versioned)\n\
        • <code>.revise &lt;id&gt; &lt;changes&gt;</code> · <code>.versions &lt;id&gt;</code> · <code>.rollback &lt;id&gt; &lt;ver&gt;</code>\n\
        • <code>.scripts</code> · <code>.show &lt;id&gt;</code> · <code>.pause &lt;id&gt;</code> · <code>.delete &lt;id&gt;</code>\n\
        • <code>.chats [filter]</code> · <code>.topics [chat_id]</code> · <code>.logs &lt;id&gt;</code> · <code>.trace [script_id]</code> · <code>.status</code> · <code>.errors</code>{url}"
    )
}

async fn render_status(runner: &Arc<Runner>) -> Result<String> {
    let scripts = runner.db.list_scripts().await?;
    let active = scripts.iter().filter(|s| s.status == "active").count();
    let drafts = scripts.iter().filter(|s| s.status == "draft").count();
    let errored = scripts.iter().filter(|s| s.status == "errored").count();
    let proposals = runner.db.list_proposals(50).await.unwrap_or_default();
    let pending_props = proposals.iter().filter(|p| p.status == "pending").count();
    let fixes = runner.db.list_fix_proposals(50).await.unwrap_or_default();
    let pending_fixes = fixes.iter().filter(|f| f.status == "pending").count();
    let llm_stats = runner.db.llm_usage_summary().await?;
    let uptime = runner.started_at.elapsed().as_secs();

    Ok(format!(
        "<b>Status (v{VERSION})</b>\n\
        • Uptime: <b>{uptime}s</b> · LLM: <code>{}/{}</code>\n\
        • Scripts: <b>{active}</b> active · <b>{drafts}</b> draft · <b>{errored}</b> errored\n\
        • Pending: <b>{pending_props}</b> proposal(s) · <b>{pending_fixes}</b> error fix(es)\n\
        • LLM 24h: <b>{}</b> reqs / <b>{}</b> tok (in-script: <b>{}</b> calls)\n\
        • Limits: {}MB RAM · {}MB sandbox DB · {} harness attempts",
        escape_html(runner.llm.provider_name()),
        escape_html(runner.llm.model_name()),
        llm_stats.requests_24h,
        llm_stats.total_tokens_24h,
        llm_stats.script_llm_calls_24h,
        runner.config.script_memory_limit_mb,
        runner.config.script_db_max_mb,
        runner.config.harness_max_attempts,
    ))
}

async fn handle_chats(runner: &Arc<Runner>, filter: &str) -> Result<String> {
    let chats = runner.tg.list_dialogs(100).await?;
    let needle = filter.trim().to_lowercase();
    let mut lines = vec!["<b>Dialogs</b>".to_string()];
    let mut shown = 0usize;
    for c in chats {
        if !needle.is_empty() && !c.title.to_lowercase().contains(&needle) {
            continue;
        }
        let forum_tag = if c.is_forum { " [forum]" } else { "" };
        lines.push(format!(
            "• <code>{}</code> — <b>{}</b> ({}{}){}",
            c.chat_id,
            escape_html(&c.title),
            escape_html(&c.chat_type),
            forum_tag,
            c.username
                .as_deref()
                .map(|u| format!(" @{}", escape_html(u)))
                .unwrap_or_default()
        ));
        shown += 1;
        if shown >= 30 {
            break;
        }
    }
    if shown == 0 {
        lines.push("<i>No matching chats found.</i>".into());
    }
    Ok(lines.join("\n"))
}

async fn handle_topics(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    self_user_id: i64,
    args: &str,
) -> Result<String> {
    let chat_id: i64 = if args.trim().is_empty() && msg.chat_id != self_user_id {
        msg.chat_id
    } else {
        args.trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Usage: .topics [chat_id]"))?
    };
    let topics = runner.tg.list_forum_topics(chat_id, 50).await?;
    let mut lines = vec![format!("<b>Forum Topics for</b> <code>{chat_id}</code>")];
    if topics.is_empty() {
        lines.push("<i>No topics returned.</i>".into());
    } else {
        for t in topics {
            lines.push(format!(
                "• <code>{}:{}</code> — {}",
                chat_id,
                t.thread_id,
                escape_html(&t.title)
            ));
        }
    }
    Ok(lines.join("\n"))
}

// ── Proposal Flow (.new / .steer / .ok / .no) ────────────────────────────

async fn handle_propose(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    self_user_id: i64,
    args: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<(ProposalRow, String)> {
    if args.trim().is_empty() {
        bail!(
            "Usage: .new <idea> (in a group/topic) or .new <chat_id>[:thread_id] <idea> (in Saved Messages)"
        );
    }

    let is_saved = msg.chat_id == self_user_id;
    let mut parts = args.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or("").trim();
    let rest = parts.next().unwrap_or("").trim();

    let (chat_id, thread_id, prompt) = if let (Ok((cid, tid)), false) =
        (parse_scope_arg(first), rest.is_empty())
    {
        (cid, tid, rest)
    } else if !is_saved {
        let tid = if msg.thread_id > 0 {
            Some(msg.thread_id)
        } else {
            None
        };
        (msg.chat_id, tid, args.trim())
    } else {
        bail!("In Saved Messages, specify the target chat: .new <chat_id>[:thread_id] <idea>");
    };

    let res = create_script_proposal(
        &runner.db,
        &runner.llm,
        chat_id,
        thread_id,
        prompt,
        replied_msg,
    )
    .await?;

    let card = format_proposal_card(&res.proposal, &res.warnings, replied_msg.is_some(), &res.traces);
    Ok((res.proposal, card))
}

async fn resolve_proposal_id(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    explicit_id: Option<i64>,
) -> Result<i64> {
    if let Some(id) = explicit_id {
        return Ok(id);
    }
    if let Some(reply_id) = msg.reply_to_msg_id {
        if let Some(p) = runner
            .db
            .get_proposal_by_bot_msg(msg.chat_id, reply_id as i64)
            .await?
        {
            return Ok(p.id);
        }
    }
    let tid = if msg.thread_id > 0 {
        Some(msg.thread_id)
    } else {
        None
    };
    if let Some(p) = runner
        .db
        .get_latest_pending_proposal_for_scope(msg.chat_id, tid)
        .await?
    {
        return Ok(p.id);
    }
    bail!("No pending proposal found here. Reply to a proposal card or pass its ID (e.g. .ok 1).")
}

async fn handle_steer(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    args: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<(ProposalRow, String)> {
    if args.trim().is_empty() {
        bail!("Usage: .steer [proposal_id] <changes>");
    }
    let (explicit_id, note) = split_optional_id_and_text(args);
    if note.is_empty() {
        bail!("Usage: .steer [proposal_id] <changes>");
    }
    let proposal_id = resolve_proposal_id(runner, msg, explicit_id).await?;
    // Don't feed the bot's own proposal card back as a user reference message
    let ctx_msg = replied_msg.filter(|m| !is_branded_bot_message(&m.text));
    let res = steer_script_proposal(&runner.db, &runner.llm, proposal_id, note, ctx_msg).await?;
    let card = format_proposal_card(&res.proposal, &res.warnings, ctx_msg.is_some(), &res.traces);
    Ok((res.proposal, card))
}

async fn handle_confirm_proposal(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    args: &str,
) -> Result<String> {
    let explicit_id = parse_optional_id(args)?;
    let proposal_id = resolve_proposal_id(runner, msg, explicit_id).await?;
    let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
    let built = implement_proposal(
        &runner.db,
        &runner.llm,
        Some(runner.tg.clone()),
        proposal_id,
        runner.config.script_max_writes_per_run,
        &limits,
        runner.config.harness_max_attempts,
    )
    .await?;

    Ok(format_script_preview(
        &built.script,
        &built.warnings,
        built.repaired,
        Some(&built.harness),
        &built.traces,
        true,
    ))
}

async fn handle_deny_proposal(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    args: &str,
) -> Result<String> {
    let explicit_id = parse_optional_id(args)?;
    let proposal_id = resolve_proposal_id(runner, msg, explicit_id).await?;
    let p = runner.db.set_proposal_status(proposal_id, "denied").await?;
    Ok(format!("🚫 Proposal <b>#P{}</b> discarded.", p.id))
}

// ── Runtime Error Fix Flow (.fix / .steerfix / .dismiss) ─────────────────

async fn resolve_fix_id(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    explicit_id: Option<i64>,
) -> Result<i64> {
    if let Some(id) = explicit_id {
        return Ok(id);
    }
    if let Some(reply_id) = msg.reply_to_msg_id {
        if let Some(f) = runner
            .db
            .get_fix_proposal_by_bot_msg(msg.chat_id, reply_id as i64)
            .await?
        {
            return Ok(f.id);
        }
    }
    let tid = if msg.thread_id > 0 {
        Some(msg.thread_id)
    } else {
        None
    };
    if let Some(f) = runner
        .db
        .get_latest_pending_fix_for_scope(msg.chat_id, tid)
        .await?
    {
        return Ok(f.id);
    }
    bail!("No pending error fix found here. Reply to an error card or pass its ID (e.g. .fix 1).")
}

async fn handle_accept_fix(runner: &Arc<Runner>, msg: &TgMessage, args: &str) -> Result<String> {
    let explicit_id = parse_optional_id(args)?;
    let fix_id = resolve_fix_id(runner, msg, explicit_id).await?;
    let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
    let applied = accept_and_apply_fix_proposal(
        &runner.db,
        &runner.llm,
        Some(runner.tg.clone()),
        fix_id,
        &limits,
        runner.config.harness_max_attempts,
    )
    .await?;

    Ok(format!(
        "✅ <b>Fix #F{fix_id} applied → #{} {} (v{}, <code>{}</code>)</b>\n{}\nUse <code>.versions {}</code> or <code>.rollback {} {}</code> anytime.",
        applied.script.id,
        escape_html(&applied.script.name),
        applied.script.version,
        escape_html(&applied.script.status),
        applied.harness.format_telegram_block(),
        applied.script.id,
        applied.script.id,
        (applied.script.version - 1).max(1),
    ))
}

async fn handle_steer_fix(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    args: &str,
) -> Result<(FixProposalRow, String)> {
    if args.trim().is_empty() {
        bail!("Usage: .steerfix [fix_id] <hint>");
    }
    let (explicit_id, note) = split_optional_id_and_text(args);
    if note.is_empty() {
        bail!("Usage: .steerfix [fix_id] <hint>");
    }
    let fix_id = resolve_fix_id(runner, msg, explicit_id).await?;
    let updated = steer_fix_proposal(&runner.db, &runner.llm, fix_id, note).await?;
    let script = runner
        .db
        .get_script(updated.script_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("Script #{} not found", updated.script_id))?;
    let card = format_concise_error_fix_card(
        &script,
        &updated.error_summary,
        "",
        Some(&updated),
        false,
        script.consecutive_errors,
    );
    Ok((updated, card))
}

async fn handle_dismiss_fix(runner: &Arc<Runner>, msg: &TgMessage, args: &str) -> Result<String> {
    let explicit_id = parse_optional_id(args)?;
    let fix_id = resolve_fix_id(runner, msg, explicit_id).await?;
    let f = runner
        .db
        .set_fix_proposal_status(fix_id, "dismissed")
        .await?;
    Ok(format!("🚫 Fix proposal <b>#F{}</b> dismissed.", f.id))
}

// ── Script Lifecycle, Revisions & Runs ───────────────────────────────────

async fn handle_revise(
    runner: &Arc<Runner>,
    args: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<String> {
    let mut parts = args.splitn(2, char::is_whitespace);
    let id_str = parts.next().unwrap_or("").trim();
    let instruction = parts.next().unwrap_or("").trim();
    let id: i64 = id_str
        .trim_start_matches('#')
        .parse()
        .map_err(|_| anyhow::anyhow!("Usage: .revise <script_id> <instruction>"))?;
    if instruction.is_empty() {
        bail!("Usage: .revise <script_id> <instruction>");
    }

    let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
    let generated = revise_existing_script(
        &runner.db,
        &runner.llm,
        Some(runner.tg.clone()),
        id,
        instruction,
        replied_msg,
        &limits,
        runner.config.harness_max_attempts,
    )
    .await?;

    Ok(format_script_preview(
        &generated.script,
        &generated.warnings,
        generated.repaired,
        Some(&generated.harness),
        &generated.traces,
        true,
    ))
}

async fn render_scripts(runner: &Arc<Runner>) -> Result<String> {
    let scripts = runner.db.list_scripts().await?;
    if scripts.is_empty() {
        return Ok("<i>No scripts yet. Use</i> <code>.new &lt;idea&gt;</code>".into());
    }
    let mut lines = vec!["<b>Scripts</b>".to_string()];
    for s in scripts.into_iter().take(25) {
        let icon = match s.status.as_str() {
            "active" => "🟢",
            "draft" => "📝",
            "paused" => "⏸️",
            "errored" => "🔴",
            _ => "⚪",
        };
        let scope = match s.thread_id {
            Some(tid) => format!("{}:{}", s.chat_id, tid),
            None => format!("{}", s.chat_id),
        };
        let badges = format!(
            "{}{}",
            if s.has_capability("db_storage") { " [🗄️ DB]" } else { "" },
            if s.has_capability("llm_call") { " [🤖 LLM]" } else { "" },
        );
        lines.push(format!(
            "{icon} <b>#{} {}</b> (v{}, <code>{}</code>, {}, <code>{}</code>){badges}\n   {}",
            s.id,
            escape_html(&s.name),
            s.version,
            escape_html(&s.status),
            escape_html(&s.trigger_kind),
            scope,
            escape_html(&truncate_chars(&s.description, 100))
        ));
    }
    Ok(lines.join("\n"))
}

async fn handle_show(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let id = parse_id_arg(args, ".show <script_id>")?;
    let script = runner
        .db
        .get_script(id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("Script #{id} not found"))?;
    let caps = parse_capabilities(&script.capabilities()).unwrap_or_default();
    let warnings = capability_warnings(&caps);
    let traces = runner
        .db
        .list_build_traces(Some("script"), Some(id), 8)
        .await
        .unwrap_or_default();
    Ok(format_script_preview(&script, &warnings, false, None, &traces, true))
}

async fn handle_approve(runner: &Arc<Runner>, msg: &TgMessage, args: &str) -> Result<String> {
    let id = match parse_optional_id(args)? {
        Some(id) => id,
        None => {
            // Find the latest draft script in this chat/topic
            let scripts = runner.db.list_scripts().await?;
            let tid = if msg.thread_id > 0 {
                Some(msg.thread_id)
            } else {
                None
            };
            scripts
                .into_iter()
                .find(|s| s.status == "draft" && s.chat_id == msg.chat_id && s.thread_id == tid)
                .map(|s| s.id)
                .ok_or_else(|| anyhow::anyhow!("Usage: .approve <script_id>"))?
        }
    };

    let script = runner.approve_script(id).await?;
    let llm_note = if script.has_capability("llm_call") {
        "\n⚠️ <b>Explicit AI cost enabled:</b> <code>llm.complete()</code> is logged &amp; daily-capped."
    } else {
        ""
    };
    Ok(format!(
        "✅ <b>Approved &amp; active: #{} {}</b> (v{})\n\
        • Trigger: <code>{}</code>{}\n\
        • Test anytime with <code>.dryrun {}</code> or run with <code>.run {}</code>.{llm_note}",
        script.id,
        escape_html(&script.name),
        script.version,
        escape_html(&script.trigger_kind),
        script
            .next_run_at
            .as_deref()
            .map(|n| format!(" · next: <code>{}</code>", escape_html(n)))
            .unwrap_or_default(),
        script.id,
        script.id,
    ))
}

async fn handle_run_cmd(
    runner: &Arc<Runner>,
    args: &str,
    dry_run: bool,
    replied_msg: Option<&TgMessage>,
) -> Result<String> {
    let usage = if dry_run {
        ".dryrun <script_id>"
    } else {
        ".run <script_id>"
    };
    let id = parse_id_arg(args, usage)?;
    let script = runner
        .db
        .get_script(id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("Script #{id} not found"))?;

    if !dry_run && script.status != "active" {
        bail!(
            "Script #{id} is '{}' — preview with .dryrun {id} and approve with .approve {id} first",
            script.status
        );
    }

    let entry = match script.trigger_kind.as_str() {
        "cron" => EntryPoint::OnSchedule,
        "on_message" => EntryPoint::OnMessage,
        "hybrid" => {
            if replied_msg.is_some() {
                EntryPoint::OnMessage
            } else {
                EntryPoint::OnSchedule
            }
        }
        _ => EntryPoint::Run,
    };

    let incoming = if entry == EntryPoint::OnMessage {
        if let Some(rm) = replied_msg {
            Some(rm.clone())
        } else {
            let scope = ScriptScope {
                chat_id: script.chat_id,
                thread_id: script.thread_id,
            };
            let recent = runner
                .tg
                .get_messages(
                    &scope,
                    HistoryQuery {
                        limit: 10,
                        ..Default::default()
                    },
                )
                .await
                .ok()
                .and_then(|msgs| {
                    msgs.into_iter()
                        .find(|m| !m.is_forwarded && !is_branded_bot_message(&m.text))
                });
            Some(recent.unwrap_or_else(|| TgMessage {
                id: 1,
                chat_id: script.chat_id,
                thread_id: script.thread_id.unwrap_or(0),
                sender_id: Some(1001),
                sender_name: "SampleUser".into(),
                sender_username: Some("sample".into()),
                sender_is_bot: false,
                text: "Sample dry-run message".into(),
                date_unix: chrono::Utc::now().timestamp(),
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![],
            }))
        }
    } else {
        None
    };

    let res = runner
        .execute_and_record(
            &script,
            entry,
            if dry_run { "dry_run" } else { "manual" },
            incoming,
            dry_run,
        )
        .await?;

    Ok(format_run_summary(&script, &res))
}

async fn handle_check(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    args: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<(SelfCheckResult, String)> {
    let target_msg = replied_msg.ok_or_else(|| {
        anyhow::anyhow!(
            "Reply to the message you want to verify, then send: .check [script_id] [optional expected behavior]"
        )
    })?;

    let trimmed = args.trim();
    let (explicit_id, expected_note): (Option<i64>, Option<&str>) = if trimmed.is_empty() {
        (None, None)
    } else if let Ok(Some(id)) = parse_optional_id(trimmed) {
        (Some(id), None)
    } else {
        let (opt_id, text) = split_optional_id_and_text(trimmed);
        (opt_id, Some(text).filter(|s| !s.is_empty()))
    };

    let script = resolve_script_for_check(runner, msg, explicit_id).await?;
    let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
    let res = self_check_script_on_message(
        &runner.db,
        &runner.llm,
        runner.tg.clone(),
        &script,
        target_msg,
        expected_note,
        &limits,
    )
    .await?;

    let card = format_self_check_card(&res);
    Ok((res, card))
}

async fn resolve_script_for_check(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    explicit_id: Option<i64>,
) -> Result<ScriptRow> {
    if let Some(id) = explicit_id {
        return runner
            .db
            .get_script(id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Script #{id} not found"));
    }

    let tid = if msg.thread_id > 0 {
        Some(msg.thread_id)
    } else {
        None
    };
    let scripts = runner.db.list_scripts().await?;
    let exact: Vec<ScriptRow> = scripts
        .iter()
        .filter(|s| s.chat_id == msg.chat_id && s.thread_id == tid)
        .cloned()
        .collect();
    let candidates = if !exact.is_empty() {
        exact
    } else {
        scripts
            .into_iter()
            .filter(|s| s.chat_id == msg.chat_id && s.thread_id.is_none())
            .collect()
    };

    match candidates.len() {
        1 => Ok(candidates.into_iter().next().unwrap()),
        0 => bail!(
            "No scripts found for this chat/topic. Specify an ID: .check <script_id> [expected]"
        ),
        _ => {
            let list = candidates
                .iter()
                .take(10)
                .map(|s| format!("• #{} {} ({})", s.id, s.name, s.status))
                .collect::<Vec<_>>()
                .join("\n");
            bail!(
                "Multiple scripts exist here — specify which one to check:\n{list}\nUsage: .check <script_id> [expected]"
            );
        }
    }
}

pub fn format_self_check_card(res: &SelfCheckResult) -> String {
    let (icon, label) = match res.verdict.as_str() {
        "pass" => ("✅", "PASS"),
        "error" => ("❌", "ERROR"),
        _ => ("⚠️", "MISMATCH"),
    };

    let mut out = format!(
        "{icon} <b>Self-Check [{label}] — #{} {}</b> (v{}, msg <code>#{}</code>)\n\
        • <b>Expected:</b> {}\n\
        • <b>Actual:</b> {}",
        res.script.id,
        escape_html(&res.script.name),
        res.script.version,
        res.target_msg_id,
        escape_html(&truncate_chars(&res.expected, 220)),
        escape_html(&truncate_chars(&res.actual, 220)),
    );

    if let Some(ref fp) = res.fix_proposal {
        out.push_str(&format!(
            "\n💡 <b>Fix #F{}:</b> {}\nReply <code>.fix</code> → test &amp; save <b>v{}</b> · <code>.steerfix &lt;hint&gt;</code> · <code>.dismiss</code>",
            fp.id,
            escape_html(&truncate_chars(&fp.fix_summary, 140)),
            res.script.version + 1,
        ));
    }

    let mut details = Vec::new();
    if let Some(matched) = res.regex_matched {
        let pat = res.script.match_regex.as_deref().unwrap_or("");
        details.push(format!(
            "<b>match_regex:</b> <code>/{}/</code> → {}",
            escape_html(pat),
            if matched { "matched" } else { "NO MATCH" }
        ));
    }
    details.push(format!(
        "<b>Dry-run replay:</b> {} ({}ms, {} action(s))",
        if res.replay.ok { "ok" } else { "error" },
        res.replay.duration_ms,
        res.replay.actions.len(),
    ));
    if !res.replay.actions.is_empty() {
        for a in res.replay.actions.iter().take(8) {
            details.push(format!(
                "• <code>{}</code> — {}",
                escape_html(&a.action),
                escape_html(&truncate_chars(&a.summary, 140))
            ));
        }
    }
    if let Some(ref err) = res.replay.error {
        details.push(format!(
            "<b>Replay error:</b> <code>{}</code>",
            escape_html(&truncate_chars(err, 400))
        ));
    }
    if !res.replay.logs.trim().is_empty() {
        details.push(format!(
            "<b>Logs:</b>\n<pre>{}</pre>",
            escape_html(&truncate_chars(res.replay.logs.trim(), 500))
        ));
    }
    if !res.diagnosis.trim().is_empty() {
        details.push(format!(
            "<b>Diagnosis:</b> {}",
            escape_html(&truncate_chars(&res.diagnosis, 400))
        ));
    }
    if !res.reasoning.trim().is_empty() {
        details.push(format!(
            "<b>🧠 CoT:</b>\n{}",
            escape_html(&truncate_chars(res.reasoning.trim(), 700))
        ));
    }
    if let Some(ref fp) = res.fix_proposal {
        details.push(format!(
            "<b>Proposed code:</b>\n<pre>{}</pre>",
            escape_html(&truncate_chars(&fp.proposed_code, 1000))
        ));
    }

    out.push_str(&format!(
        "\n<blockquote expandable>{}</blockquote>",
        details.join("\n")
    ));
    out
}

async fn handle_ask(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    self_user_id: i64,
    args: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<String> {
    let (explicit_id, question) = split_optional_id_and_text(args);
    if question.trim().is_empty() {
        bail!("Usage: .ask [script_id] <question>");
    }

    let is_saved = msg.chat_id == self_user_id;
    let current_chat_id = if is_saved { None } else { Some(msg.chat_id) };
    let current_thread_id = if is_saved {
        None
    } else if msg.thread_id > 0 {
        Some(msg.thread_id)
    } else {
        None
    };

    let ctx_msg = replied_msg.filter(|m| !is_branded_bot_message(&m.text));
    let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
    let res = ask_about_scripts(
        &runner.db,
        &runner.llm,
        explicit_id,
        current_chat_id,
        current_thread_id,
        question,
        ctx_msg,
        &limits,
    )
    .await?;

    Ok(format_ask_reply(&res))
}

pub fn format_ask_reply(res: &AskResult) -> String {
    let scope_badge = if res.focused_script_ids.is_empty() {
        String::new()
    } else {
        let ids = res
            .focused_script_ids
            .iter()
            .map(|id| format!("#{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(" <i>({ids})</i>")
    };

    let mut out = format!(
        "💬 <b>Answer</b>{scope_badge}\n{}",
        escape_html(&res.answer)
    );

    if !res.reasoning.trim().is_empty() {
        out.push_str(&format!(
            "\n<blockquote expandable><b>🧠 Reasoning:</b>\n{}</blockquote>",
            escape_html(&truncate_chars(res.reasoning.trim(), 700))
        ));
    }
    out
}

async fn handle_set_status(runner: &Arc<Runner>, args: &str, status: &str) -> Result<String> {
    let id = parse_id_arg(args, ".pause <script_id>")?;
    let script = runner.db.set_script_status(id, status).await?;
    Ok(format!(
        "⏸️ Script <b>#{} ({})</b> is now <code>{}</code>.",
        script.id,
        escape_html(&script.name),
        escape_html(&script.status)
    ))
}

async fn handle_delete(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let id = parse_id_arg(args, ".delete <script_id>")?;
    if runner.db.delete_script(id).await? {
        let _ = SandboxDb::reset_script_db(&runner.config.sandbox_db_dir, id);
        Ok(format!("🗑️ Deleted script <b>#{id}</b> and its sandbox DB/KV/history."))
    } else {
        bail!("Script #{id} not found");
    }
}

async fn handle_versions(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let id = parse_id_arg(args, ".versions <script_id>")?;
    let revs = runner.db.list_script_revisions(id).await?;
    if revs.is_empty() {
        bail!("No revisions found for script #{id}");
    }
    let mut lines = vec![format!("<b>Version History — Script #{id}</b>")];
    for r in revs.into_iter().take(12) {
        let summary = if r.change_summary.trim().is_empty() {
            "Snapshot".to_string()
        } else {
            truncate_chars(&r.change_summary, 90)
        };
        lines.push(format!(
            "• <b>v{}</b> [<code>{}</code>] — {} ({})",
            r.version,
            escape_html(&r.change_source),
            escape_html(&summary),
            escape_html(&r.created_at),
        ));
    }
    lines.push(format!(
        "Rollback: <code>.rollback {id} &lt;version&gt;</code>"
    ));
    Ok(lines.join("\n"))
}

async fn handle_rollback(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let mut parts = args.split_whitespace();
    let id: i64 = parts
        .next()
        .and_then(|s| s.trim_start_matches('#').parse().ok())
        .ok_or_else(|| anyhow::anyhow!("Usage: .rollback <script_id> <version>"))?;
    let ver: i64 = parts
        .next()
        .and_then(|s| s.trim_start_matches('v').parse().ok())
        .ok_or_else(|| anyhow::anyhow!("Usage: .rollback <script_id> <version>"))?;

    let rolled = runner.db.rollback_script_to_version(id, ver).await?;
    Ok(format!(
        "⏪ Rolled back <b>#{} {}</b> to <b>v{ver}</b> → saved as <b>v{}</b> (<code>draft</code>).\nReview with <code>.dryrun {}</code> or activate with <code>.approve {}</code>.",
        rolled.id,
        escape_html(&rolled.name),
        rolled.version,
        rolled.id,
        rolled.id,
    ))
}

async fn handle_logs(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let id = parse_id_arg(args, ".logs <script_id>")?;
    let runs = runner.db.list_script_runs(id, 5).await?;
    if runs.is_empty() {
        return Ok(format!("<i>No execution runs recorded for script #{id}.</i>"));
    }
    let mut lines = vec![format!("<b>Recent Runs for Script #{id}</b>")];
    for r in runs {
        let icon = if r.status == "ok" { "✅" } else { "❌" };
        let mode = if r.dry_run != 0 { " [DRY]" } else { "" };
        let llm_info = if r.llm_calls > 0 {
            format!(" · 🤖 {} LLM ({} tok)", r.llm_calls, r.llm_tokens)
        } else {
            String::new()
        };
        lines.push(format!(
            "{icon} <b>#{}</b> ({}{mode}) · {}ms{llm_info}{}",
            r.id,
            escape_html(&r.trigger_source),
            r.duration_ms,
            r.error_message
                .as_deref()
                .map(|e| format!(
                    "\n   <code>{}</code>",
                    escape_html(&truncate_chars(e, 140))
                ))
                .unwrap_or_default()
        ));
    }
    Ok(lines.join("\n"))
}

async fn handle_traces(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let traces = if let Some(id) = parse_optional_id(args)? {
        runner
            .db
            .list_build_traces(Some("script"), Some(id), 10)
            .await?
    } else {
        runner.db.list_build_traces(None, None, 10).await?
    };
    if traces.is_empty() {
        return Ok("<i>No LLM build traces / CoT recorded yet.</i>".into());
    }
    let mut blocks = vec!["🧠 <b>Recent Build Logs &amp; LLM CoT</b>".to_string()];
    for t in traces.into_iter().take(4) {
        let icon = if t.status == "ok" { "✅" } else { "❌" };
        let model = t.model.as_deref().unwrap_or("sandbox");
        let eid = t
            .entity_id
            .map(|i| format!("#{i}"))
            .unwrap_or_else(|| "#?".into());
        let mut inner = Vec::new();
        if !t.log_text.trim().is_empty() {
            inner.push(format!(
                "<b>Log:</b>\n{}",
                escape_html(&truncate_chars(t.log_text.trim(), 350))
            ));
        }
        if !t.reasoning_text.trim().is_empty() {
            inner.push(format!(
                "<b>CoT:</b>\n{}",
                escape_html(&truncate_chars(t.reasoning_text.trim(), 450))
            ));
        }
        blocks.push(format!(
            "{icon} <b>{}</b> ({} {eid}) · <code>{}</code> · {}ms · {} tok\n<blockquote expandable>{}</blockquote>",
            escape_html(&t.stage),
            escape_html(&t.entity_kind),
            escape_html(model),
            t.duration_ms,
            t.tokens,
            if inner.is_empty() {
                "<i>No details</i>".to_string()
            } else {
                inner.join("\n")
            }
        ));
    }
    Ok(blocks.join("\n"))
}

async fn handle_errors(runner: &Arc<Runner>) -> Result<String> {
    let errs = runner.db.list_error_logs(10).await?;
    if errs.is_empty() {
        return Ok("✅ <i>No recorded error logs.</i>".into());
    }
    let mut lines = vec!["<b>Recent Error Logs</b>".to_string()];
    for e in errs {
        lines.push(format!(
            "• <b>#{}</b> [<code>{}</code>] — <code>{}</code>",
            e.id,
            escape_html(&e.source),
            escape_html(&truncate_chars(&e.message, 150))
        ));
    }
    Ok(lines.join("\n"))
}

// ── Concise Expandable Telegram Cards ────────────────────────────────────

pub fn format_proposal_card(
    proposal: &ProposalRow,
    warnings: &[String],
    used_reply_ctx: bool,
    traces: &[BuildTraceRow],
) -> String {
    let scope = match proposal.thread_id {
        Some(tid) => format!("{}:{tid}", proposal.chat_id),
        None => format!("{}", proposal.chat_id),
    };
    let ctx_badge = if used_reply_ctx {
        " · ↩️ read replied msg"
    } else {
        ""
    };
    let mut out = format!(
        "📋 <b>Proposal #P{}</b> (scope <code>{}</code>{ctx_badge})\n{}",
        proposal.id, scope, proposal.proposal_markdown
    );
    if let Some(cot_block) = format_traces_expandable(traces) {
        out.push_str(&format!("\n{cot_block}"));
    }
    for w in warnings {
        out.push_str(&format!("\n⚠️ <b>{}</b>", escape_html(w)));
    }
    out.push_str(&format!(
        "\n\nReply: <code>.ok</code> to build &amp; test · <code>.steer &lt;changes&gt;</code> · <code>.no</code> (or <code>.ok {}</code>)",
        proposal.id
    ));
    out
}

fn format_traces_expandable(traces: &[BuildTraceRow]) -> Option<String> {
    let total = traces.len();
    let recent: Vec<&BuildTraceRow> = traces.iter().take(2).collect();
    let mut lines = Vec::new();
    for t in recent.into_iter().rev() {
        let icon = if t.status == "ok" { "✓" } else { "✗" };
        lines.push(format!(
            "{icon} <b>{}</b> ({}ms, {} tok)",
            escape_html(&t.stage),
            t.duration_ms,
            t.tokens
        ));
        if !t.reasoning_text.trim().is_empty() {
            lines.push(format!(
                "🧠 {}",
                escape_html(&truncate_chars(t.reasoning_text.trim(), 280))
            ));
        }
        if !t.log_text.trim().is_empty() {
            lines.push(escape_html(&truncate_chars(t.log_text.trim(), 180)));
        }
    }
    if total > 2 {
        lines.push(format!(
            "… (+{} older trace(s) — use .trace or Web Studio)",
            total - 2
        ));
    }
    if lines.is_empty() {
        None
    } else {
        Some(format!(
            "<blockquote expandable><b>🧠 LLM CoT &amp; Build Log:</b>\n{}</blockquote>",
            lines.join("\n")
        ))
    }
}

/// Formats an instant runtime error card posted immediately while the LLM diagnoses
/// the failure and prepares a fix proposal (later edited in place by `format_concise_error_fix_card`).
pub fn format_concise_error_diagnosing_card(
    script: &ScriptRow,
    error_text: &str,
    logs_text: &str,
    paused_by_breaker: bool,
    consecutive: i64,
) -> String {
    let first_err_line = error_text.lines().next().unwrap_or(error_text).trim();
    let mut out = format!(
        "❌ <b>#{} {}</b> (v{}): <code>{}</code>",
        script.id,
        escape_html(&script.name),
        script.version,
        escape_html(&truncate_chars(first_err_line, 110))
    );
    if paused_by_breaker {
        out.push_str(&format!(" · ⚠️ Auto-paused ({consecutive}x)"));
    }
    out.push_str("\n⏳ <i>Diagnosing error &amp; drafting fix...</i>");

    let mut expanded_parts = vec![format!(
        "<b>Full error:</b>\n<code>{}</code>",
        escape_html(&truncate_chars(error_text, 900))
    )];
    if !logs_text.trim().is_empty() {
        expanded_parts.push(format!(
            "<b>Logs:</b>\n<pre>{}</pre>",
            escape_html(&truncate_chars(logs_text.trim(), 600))
        ));
    }
    out.push_str(&format!(
        "\n<blockquote expandable>{}</blockquote>",
        expanded_parts.join("\n")
    ));
    out
}

/// Formats a super concise Error + LLM Fix Proposal card for group/topic delivery,
/// tucking stack traces, logs, and proposed code inside Telegram's `<blockquote expandable>`.
pub fn format_concise_error_fix_card(
    script: &ScriptRow,
    error_text: &str,
    logs_text: &str,
    fix: Option<&FixProposalRow>,
    paused_by_breaker: bool,
    consecutive: i64,
) -> String {
    let first_err_line = error_text
        .lines()
        .next()
        .unwrap_or(error_text)
        .trim();
    let mut out = format!(
        "❌ <b>#{} {}</b> (v{}): <code>{}</code>",
        script.id,
        escape_html(&script.name),
        script.version,
        escape_html(&truncate_chars(first_err_line, 110))
    );

    if paused_by_breaker {
        out.push_str(&format!(" · ⚠️ Auto-paused ({consecutive}x)"));
    }

    let mut expanded_parts = vec![format!(
        "<b>Full error:</b>\n<code>{}</code>",
        escape_html(&truncate_chars(error_text, 900))
    )];

    if !logs_text.trim().is_empty() {
        expanded_parts.push(format!(
            "<b>Logs:</b>\n<pre>{}</pre>",
            escape_html(&truncate_chars(logs_text.trim(), 600))
        ));
    }

    if let Some(fp) = fix {
        out.push_str(&format!(
            "\n💡 <b>Fix #F{}:</b> {}\nReply <code>.fix</code> → test &amp; save <b>v{}</b> · <code>.steerfix &lt;hint&gt;</code> · <code>.dismiss</code>",
            fp.id,
            escape_html(&truncate_chars(&fp.fix_summary, 140)),
            script.version + 1,
        ));
        expanded_parts.push(format!(
            "<b>Diagnosis:</b> {}",
            escape_html(&truncate_chars(&fp.diagnosis_text, 400))
        ));
        expanded_parts.push(format!(
            "<b>Proposed code:</b>\n<pre>{}</pre>",
            escape_html(&truncate_chars(&fp.proposed_code, 1200))
        ));
    } else {
        out.push_str(&format!(
            "\n<i>Auto-diagnosis unavailable.</i> Use <code>.revise {} &lt;fix&gt;</code> or <code>.logs {}</code>.",
            script.id, script.id
        ));
    }

    out.push_str(&format!(
        "\n<blockquote expandable>{}</blockquote>",
        expanded_parts.join("\n")
    ));
    out
}

fn format_script_preview(
    script: &ScriptRow,
    warnings: &[String],
    repaired: bool,
    harness: Option<&HarnessReport>,
    traces: &[BuildTraceRow],
    include_code: bool,
) -> String {
    let scope = match script.thread_id {
        Some(tid) => format!("{}:{tid}", script.chat_id),
        None => format!("{} (all topics)", script.chat_id),
    };
    let caps = script.capabilities().join(", ");
    let mut out = format!(
        "📝 <b>Draft #{} — {}</b> (v{}, <code>{}</code>){}\n\
        {}\n\
        • Scope: <code>{}</code> · Trigger: <code>{}</code>{}{}\n\
        • Caps: <code>{}</code>",
        script.id,
        escape_html(&script.name),
        script.version,
        escape_html(&script.status),
        if repaired { " [auto-repaired]" } else { "" },
        escape_html(&script.description),
        scope,
        escape_html(&script.trigger_kind),
        script
            .cron_expr
            .as_deref()
            .map(|c| format!(" ({})", escape_html(c)))
            .unwrap_or_default(),
        script
            .match_regex
            .as_deref()
            .map(|r| format!(" /<code>{}</code>/", escape_html(r)))
            .unwrap_or_default(),
        if caps.is_empty() {
            "none".to_string()
        } else {
            escape_html(&caps)
        },
    );

    if let Some(h) = harness {
        out.push_str(&format!("\n{}", h.format_telegram_block()));
    }

    for w in warnings {
        out.push_str(&format!("\n⚠️ <b>{}</b>", escape_html(w)));
    }

    if script.status == "draft" {
        out.push_str(&format!(
            "\nNext: <code>.approve {}</code> to activate · <code>.dryrun {}</code> · <code>.revise {} &lt;changes&gt;</code>",
            script.id, script.id, script.id
        ));
    }

    if let Some(cot_block) = format_traces_expandable(traces) {
        out.push_str(&format!("\n{cot_block}"));
    }

    if include_code {
        let code_budget = if harness.is_some() || !traces.is_empty() {
            900
        } else {
            1400
        };
        let snippet = truncate_chars(&script.code, code_budget);
        out.push_str(&format!(
            "\n<blockquote expandable><b>Code:</b>\n<pre>{}</pre></blockquote>",
            escape_html(&snippet)
        ));
    }
    out
}

fn format_run_summary(script: &ScriptRow, res: &ExecutionResult) -> String {
    let mode = if res.dry_run { "DRY-RUN" } else { "RUN" };
    let icon = if res.ok { "✅" } else { "❌" };
    let mut out = format!(
        "{icon} <b>[{mode}] #{} {}</b> (v{}) · {}ms",
        script.id,
        escape_html(&script.name),
        script.version,
        res.duration_ms
    );

    if res.llm_calls > 0 {
        out.push_str(&format!(
            " · 🤖 {} LLM ({} tok)",
            res.llm_calls, res.llm_tokens
        ));
    }

    let mut details = Vec::new();
    if !res.actions.is_empty() {
        details.push("<b>Actions:</b>".to_string());
        for a in res.actions.iter().take(10) {
            let tag = if a.simulated { "[sim]" } else { "[real]" };
            details.push(format!(
                "• {tag} <code>{}</code> — {}",
                escape_html(&a.action),
                escape_html(&truncate_chars(&a.summary, 160))
            ));
        }
    }
    if !res.logs.trim().is_empty() {
        details.push(format!(
            "<b>Logs:</b>\n<pre>{}</pre>",
            escape_html(&truncate_chars(res.logs.trim(), 900))
        ));
    }
    if let Some(ref err) = res.error {
        out.push_str(&format!(
            "\n<code>{}</code>",
            escape_html(&truncate_chars(err.lines().next().unwrap_or(err), 120))
        ));
        details.push(format!(
            "<b>Full error:</b>\n<code>{}</code>",
            escape_html(&truncate_chars(err, 800))
        ));
    }
    if !details.is_empty() {
        out.push_str(&format!(
            "\n<blockquote expandable>{}</blockquote>",
            details.join("\n")
        ));
    }
    out
}

fn parse_scope_arg(raw: &str) -> Result<(i64, Option<i64>)> {
    if let Some((chat_s, thread_s)) = raw.split_once(':') {
        let chat_id: i64 = chat_s
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid chat_id in '{raw}'"))?;
        let thread_id: i64 = thread_s
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid thread_id in '{raw}'"))?;
        Ok((chat_id, Some(thread_id)))
    } else {
        let chat_id: i64 = raw
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid chat_id in '{raw}'"))?;
        Ok((chat_id, None))
    }
}

fn parse_id_arg(raw: &str, usage: &str) -> Result<i64> {
    raw.trim()
        .trim_start_matches('#')
        .trim_start_matches('P')
        .trim_start_matches('p')
        .trim_start_matches('F')
        .trim_start_matches('f')
        .parse::<i64>()
        .map_err(|_| anyhow::anyhow!("Usage: {usage}"))
}

fn parse_optional_id(raw: &str) -> Result<Option<i64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let cleaned = trimmed
        .trim_start_matches('#')
        .trim_start_matches('P')
        .trim_start_matches('p')
        .trim_start_matches('F')
        .trim_start_matches('f');
    let id = cleaned
        .parse::<i64>()
        .map_err(|_| anyhow::anyhow!("Invalid numeric ID '{trimmed}'"))?;
    Ok(Some(id))
}

fn split_optional_id_and_text(raw: &str) -> (Option<i64>, &str) {
    let trimmed = raw.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("").trim();
    if !rest.is_empty() {
        let cleaned = first
            .trim_start_matches('#')
            .trim_start_matches('P')
            .trim_start_matches('p')
            .trim_start_matches('F')
            .trim_start_matches('f');
        if let Ok(id) = cleaned.parse::<i64>() {
            return (Some(id), rest);
        }
    }
    (None, trimmed)
}
