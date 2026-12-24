use crate::control_bot::{ControlTopic, OriginRef};
use crate::db::{FixProposalRow, ProposalRow, ScriptRow};
use crate::format::{escape_html, truncate_chars};
use crate::generator::{
    accept_and_apply_fix_proposal, approve_and_refine_proposal_context, ask_multi_source,
    create_script_proposal, deny_proposal_context,
    discover_and_sanitize_samples_for_script_edit_tier1, discover_and_sanitize_samples_tier1,
    implement_proposal, parse_proposal_context_samples, parse_proposal_retrieval_plan,
    revise_existing_script_with_samples, self_check_script_on_message, steer_script_proposal,
    AskScope, ContextSampleMessage,
};
use crate::runner::Runner;
use crate::sandbox::capabilities::{parse_capabilities, validate_runner_and_capabilities};
use crate::sandbox::db::SandboxDb;
use crate::tg::bot_api::{BotUpdate, InlineButton, InlineKeyboard};
use crate::tg::{ScriptScope, TgMessage};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Strict start-of-message command check: ONLY `.script`, `.ask`, or `.help`
/// at the very beginning of an outgoing owner message are recognized.
/// Mentioning a command anywhere else in a sentence is ignored.
pub fn is_known_command(text: &str) -> bool {
    let trimmed = text.trim_start();
    for cmd in [".script", ".ask", ".help"] {
        if let Some(rest) = trimmed.strip_prefix(cmd) {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                return true;
            }
        }
    }
    false
}

/// Parses a strict start-of-message command into `(cmd, rest)`.
pub fn parse_strict_command(text: &str) -> Option<(&'static str, &str)> {
    let trimmed = text.trim_start();
    for cmd in [".script", ".ask", ".help"] {
        if let Some(rest) = trimmed.strip_prefix(cmd) {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                return Some((cmd, rest.trim()));
            }
        }
    }
    None
}

/// Sends an online indicator to Control Bot -> Alerts & Self-Healing (fallback: Saved Messages).
pub async fn notify_online(runner: &Arc<Runner>) {
    let scripts = runner.db.list_scripts().await.unwrap_or_default();
    let active = scripts.iter().filter(|s| s.status == "active").count();
    let workers = runner.worker_pool.active_aliases().await;
    let worker_note = if workers.is_empty() {
        "none".to_string()
    } else {
        workers
            .iter()
            .map(|a| format!("bot:{a}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let msg = format!(
        "🟢 <b>tgfucina online</b>\n\
        Active scripts: <b>{active}</b> / {} · Workers: <code>{}</code>\n\
        Tier 1 (Gatekeeper): <code>{}/{}</code> · Tier 2 (Engineer): <code>{}</code>",
        scripts.len(),
        escape_html(&worker_note),
        escape_html(runner.llm.provider_name()),
        escape_html(runner.llm.model_name()),
        if runner.llm.has_anthropic_override() {
            "anthropic"
        } else {
            "unconfigured"
        }
    );
    if runner.control_bot.is_configured() {
        let _ = runner
            .control_bot
            .send(ControlTopic::Alerts, None, &msg, None)
            .await;
    } else {
        let _ = runner.tg.send_saved_message(&msg).await;
    }
}

/// Sends an offline indicator on graceful shutdown.
pub async fn notify_offline(runner: &Arc<Runner>, reason: &str) {
    let msg = format!(
        "🔴 <b>tgfucina offline</b>\nReason: <code>{}</code>",
        escape_html(reason)
    );
    if runner.control_bot.is_configured() {
        let _ = runner
            .control_bot
            .send(ControlTopic::Alerts, None, &msg, None)
            .await;
    } else {
        let _ = runner.tg.send_saved_message(&msg).await;
    }
}

/// Routes a strict owner command intercepted by the Userbot Controller.
/// INVARIANT: Never replies directly in the originating chat — 100% of responses
/// are sent to the dedicated topics of the Control Bot DM with an origin link.
pub async fn handle_command(
    runner: &Arc<Runner>,
    msg: &TgMessage,
    _self_user_id: i64,
    replied_msg: Option<&TgMessage>,
) -> Result<()> {
    let Some((cmd, args)) = parse_strict_command(&msg.text) else {
        return Ok(());
    };
    let origin = OriginRef {
        chat_id: msg.chat_id,
        thread_id: if msg.thread_id > 0 {
            Some(msg.thread_id)
        } else {
            None
        },
        msg_id: Some(msg.id),
    };

    match cmd {
        ".help" => handle_help(runner, &origin, args).await,
        ".ask" => handle_ask(runner, &origin, args).await,
        ".script" => handle_script_command(runner, &origin, args, replied_msg).await,
        _ => Ok(()),
    }
}

// ── .help [script | ask | arch] ──────────────────────────────────────────

async fn handle_help(runner: &Arc<Runner>, origin: &OriginRef, args: &str) -> Result<()> {
    let tab = match args.trim().to_lowercase().as_str() {
        "ask" => "ask",
        "arch" | "architecture" | "privacy" | "runners" => "arch",
        _ => "script",
    };
    let (html, kb) = render_help_tab(tab);
    let _ = runner
        .control_bot
        .send(ControlTopic::Ask, Some(origin), &html, Some(&kb))
        .await?;
    Ok(())
}

pub fn render_help_tab(tab: &str) -> (String, InlineKeyboard) {
    let html = match tab {
        "ask" => String::from(
            "📘 <b>tgfucina Help — .ask (Multi-Source Read-Only)</b>\n\n\
            Syntax: <code>.ask [scope] &lt;question&gt;</code>\n\
            Strictly read-only — never modifies scripts, DBs, or chats.\n\n\
            <b>Scopes:</b>\n\
            • <code>.ask chat &lt;q&gt;</code> — local chat/topic history (private Tier 1 Hetzner)\n\
            • <code>.ask script &lt;name&gt; &lt;q&gt;</code> — inspect script logic, triggers &amp; logs\n\
            • <code>.ask db &lt;name&gt; &lt;q&gt;</code> — plain-language read-only SQL on script data\n\
            • <code>.ask web &lt;q&gt;</code> — live external web search (SearXNG)\n\
            • <code>.ask &lt;q&gt;</code> — auto-routes by intent",
        ),
        "arch" => String::from(
            "🛡️ <b>tgfucina Help — Runners &amp; Privacy Architecture</b>\n\n\
            <b>Execution Runners:</b>\n\
            • <code>userbot:silent</code> — passive observer; private DB + Control Bot alerts only (blocked from public writes/reactions)\n\
            • <code>userbot:active</code> — acts as owner; requires risk review, 2-step activation, shadow-first default, anti-loop, and hard rate limits\n\
            • <code>bot:&lt;alias&gt;</code> — executes via Worker Bot Pool (branded public messages + inline buttons)\n\n\
            <b>Two-Tier Privacy Firewall:</b>\n\
            • <b>Tier 1 (Hetzner Open Model):</b> sole access to raw local chat history; selects &amp; redacts minimal samples and handles private <code>.ask chat</code>\n\
            • <b>Tier 2 (Anthropic):</b> plans, engineers, tests &amp; heals scripts; strictly isolated from raw chat history unless sanitized samples are explicitly approved\n\n\
            <b>Invariants:</b> start-of-message commands only · explicit <code>&lt;name&gt;</code> targeting · forwarded messages ignored · explicit chat/topic whitelist · no editing/deleting human messages.",
        ),
        _ => String::from(
            "📜 <b>tgfucina Help — .script Commands</b>\n\n\
            All commands must start the message; responses always go to this Control Bot.\n\n\
            • <code>.script new &lt;prompt&gt;</code> — plan a new automation (whitelists current chat/topic)\n\
            • <code>.script edit &lt;name&gt; &lt;changes&gt;</code> — revise script &amp; create new version\n\
            • <code>.script allow &lt;name&gt;</code> / <code>disallow &lt;name&gt;</code> — manage chat/topic whitelist\n\
            • <code>.script check &lt;name&gt;</code> <i>(reply to msg)</i> — isolated dry-run check\n\
            • <code>.script shadow &lt;name&gt;</code> — toggle shadow output mode\n\
            • <code>.script logs &lt;name&gt;</code> — show recent runs &amp; errors\n\
            • <code>.script rollback &lt;name&gt; [ver]</code> — revert to previous/specified version\n\
            • <code>.script list [all]</code> — list scripts in current chat/topic (or all)\n\
            • <code>.script pause &lt;name&gt;</code> / <code>resume &lt;name&gt;</code> — pause or resume\n\
            • <code>.script runner &lt;name&gt; &lt;target&gt;</code> — migrate runner (<code>userbot:silent</code>, <code>userbot:active</code>, <code>bot:&lt;alias&gt;</code>)\n\
            • <code>.script del &lt;name&gt;</code> — disable &amp; ask before deleting private data",
        ),
    };

    let kb = InlineKeyboard::new(vec![vec![
        InlineButton::callback(
            if tab == "script" { "• .script •" } else { ".script" },
            "help:tab:script",
        ),
        InlineButton::callback(
            if tab == "ask" { "• .ask •" } else { ".ask" },
            "help:tab:ask",
        ),
        InlineButton::callback(
            if tab == "arch" { "• Arch & Privacy •" } else { "Arch & Privacy" },
            "help:tab:arch",
        ),
    ]]);
    (html, kb)
}

// ── .ask [scope] <question> ──────────────────────────────────────────────

pub fn parse_ask_args(args: &str) -> (AskScope, String) {
    let trimmed = args.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("").trim();

    match first.to_lowercase().as_str() {
        "chat" if !rest.is_empty() => (AskScope::Chat, rest.to_string()),
        "web" if !rest.is_empty() => (AskScope::Web, rest.to_string()),
        "script" if !rest.is_empty() => {
            let mut sp = rest.splitn(2, char::is_whitespace);
            let name = sp.next().unwrap_or("").trim();
            let q = sp.next().unwrap_or("").trim();
            if !name.is_empty() && !q.is_empty() {
                (AskScope::Script(name.to_string()), q.to_string())
            } else {
                (AskScope::Auto, trimmed.to_string())
            }
        }
        "db" if !rest.is_empty() => {
            let mut sp = rest.splitn(2, char::is_whitespace);
            let name = sp.next().unwrap_or("").trim();
            let q = sp.next().unwrap_or("").trim();
            if !name.is_empty() && !q.is_empty() {
                (AskScope::Db(name.to_string()), q.to_string())
            } else {
                (AskScope::Auto, trimmed.to_string())
            }
        }
        _ => (AskScope::Auto, trimmed.to_string()),
    }
}

async fn handle_ask(runner: &Arc<Runner>, origin: &OriginRef, args: &str) -> Result<()> {
    if args.trim().is_empty() {
        let _ = runner
            .control_bot
            .send(
                ControlTopic::Ask,
                Some(origin),
                "❓ Usage: <code>.ask [chat|script &lt;name&gt;|db &lt;name&gt;|web] &lt;question&gt;</code>",
                None,
            )
            .await?;
        return Ok(());
    }

    let (scope, question) = parse_ask_args(args);
    let progress_id = runner
        .control_bot
        .send(
            ControlTopic::Ask,
            Some(origin),
            &format!(
                "⏳ <b>Querying ({})...</b>\n<i>{}</i>",
                escape_html(&scope.label()),
                escape_html(&truncate_chars(&question, 160))
            ),
            None,
        )
        .await?;

    let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
    match ask_multi_source(
        &runner.db,
        &runner.llm,
        Some(runner.tg.clone()),
        &runner.web_search,
        &limits,
        scope,
        &question,
        Some(origin.chat_id),
        origin.thread_id,
    )
    .await
    {
        Ok((resolved_label, res)) => {
            let tools_line = if res.tool_calls.is_empty() {
                String::new()
            } else {
                let joined = res
                    .tool_calls
                    .iter()
                    .map(|tc| format!("{} ({}ms)", tc.tool, tc.duration_ms))
                    .collect::<Vec<_>>()
                    .join(" · ");
                format!("\n🔧 <i>{}</i>", escape_html(&joined))
            };
            let body = format!(
                "💬 <b>Ask</b> <code>{}</code>{}\n\n{}",
                escape_html(&resolved_label),
                tools_line,
                escape_html(&res.answer)
            );
            let _ = runner
                .control_bot
                .edit(ControlTopic::Ask, progress_id, Some(origin), &body, None)
                .await;
        }
        Err(err) => {
            let err_body = format!(
                "❌ <b>Ask failed:</b> <code>{}</code>",
                escape_html(&truncate_chars(&err.to_string(), 320))
            );
            let _ = runner
                .control_bot
                .edit(ControlTopic::Ask, progress_id, Some(origin), &err_body, None)
                .await;
        }
    }
    Ok(())
}

// ── .script <subcommand> ─────────────────────────────────────────────────

async fn handle_script_command(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    args: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<()> {
    let mut parts = args.splitn(2, char::is_whitespace);
    let sub = parts.next().unwrap_or("").trim().to_lowercase();
    let rest = parts.next().unwrap_or("").trim();

    match sub.as_str() {
        "" => {
            let (html, kb) = render_help_tab("script");
            let _ = runner
                .control_bot
                .send(ControlTopic::Ask, Some(origin), &html, Some(&kb))
                .await?;
            Ok(())
        }
        "new" => handle_script_new(runner, origin, rest, replied_msg).await,
        "list" => handle_script_list(runner, origin, rest).await,
        "edit" => {
            let (name, changes) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Proposals, name, ".script edit <name> <changes>").await?
            else {
                return Ok(());
            };
            if changes.is_empty() {
                let _ = runner
                    .control_bot
                    .send(
                        ControlTopic::Proposals,
                        Some(origin),
                        &format!(
                            "❓ Usage: <code>.script edit {} &lt;changes&gt;</code>",
                            escape_html(&script.name)
                        ),
                        None,
                    )
                    .await?;
                return Ok(());
            }
            handle_script_edit(runner, origin, &script, changes, replied_msg).await
        }
        "allow" => {
            let (name, _) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Proposals, name, ".script allow <name>").await?
            else {
                return Ok(());
            };
            runner
                .db
                .add_script_scope(script.id, origin.chat_id, origin.thread_id)
                .await?;
            let _ = runner
                .control_bot
                .send(
                    ControlTopic::Proposals,
                    Some(origin),
                    &format!(
                        "✅ Added this chat/topic to whitelist for <code>{}</code> (runner: <code>{}</code>).",
                        escape_html(&script.name),
                        escape_html(&script.runner)
                    ),
                    None,
                )
                .await?;
            Ok(())
        }
        "disallow" => {
            let (name, _) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Proposals, name, ".script disallow <name>").await?
            else {
                return Ok(());
            };
            let removed = runner
                .db
                .remove_script_scope_by_target(script.id, origin.chat_id, origin.thread_id)
                .await?;
            let msg = if removed {
                format!(
                    "🚫 Removed this chat/topic from whitelist for <code>{}</code>.",
                    escape_html(&script.name)
                )
            } else {
                format!(
                    "ℹ️ This chat/topic was not in the whitelist for <code>{}</code>.",
                    escape_html(&script.name)
                )
            };
            let _ = runner
                .control_bot
                .send(ControlTopic::Proposals, Some(origin), &msg, None)
                .await?;
            Ok(())
        }
        "check" => {
            let (name, note) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Logs, name, ".script check <name> (reply to a message)").await?
            else {
                return Ok(());
            };
            let Some(target_msg) = replied_msg else {
                let _ = runner
                    .control_bot
                    .send(
                        ControlTopic::Logs,
                        Some(origin),
                        &format!(
                            "❓ Reply to a message with <code>.script check {}</code> to dry-run against it.",
                            escape_html(&script.name)
                        ),
                        None,
                    )
                    .await?;
                return Ok(());
            };
            handle_script_check(runner, origin, &script, target_msg, note).await
        }
        "shadow" => {
            let (name, _) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Shadow, name, ".script shadow <name>").await?
            else {
                return Ok(());
            };
            let next_shadow = !script.is_shadow();
            let updated = runner
                .db
                .set_script_shadow_mode(script.id, next_shadow)
                .await?;
            let state_str = if updated.is_shadow() {
                "👻 <b>Shadow Mode ON</b> (public messages/reactions diverted here)"
            } else {
                "🟢 <b>Shadow Mode OFF</b> (live public execution)"
            };
            let _ = runner
                .control_bot
                .send(
                    ControlTopic::Shadow,
                    Some(origin),
                    &format!("<code>{}</code>: {state_str}", escape_html(&updated.name)),
                    None,
                )
                .await?;
            Ok(())
        }
        "logs" => {
            let (name, _) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Logs, name, ".script logs <name>").await?
            else {
                return Ok(());
            };
            handle_script_logs(runner, origin, &script).await
        }
        "rollback" => {
            let (name, ver_str) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Alerts, name, ".script rollback <name> [version]").await?
            else {
                return Ok(());
            };
            handle_script_rollback(runner, origin, &script, ver_str).await
        }
        "pause" => {
            let (name, _) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Proposals, name, ".script pause <name>").await?
            else {
                return Ok(());
            };
            runner.db.set_script_status(script.id, "paused").await?;
            let _ = runner
                .control_bot
                .send(
                    ControlTopic::Proposals,
                    Some(origin),
                    &format!(
                        "⏸️ Paused <code>{}</code> (stored data preserved).",
                        escape_html(&script.name)
                    ),
                    None,
                )
                .await?;
            Ok(())
        }
        "resume" => {
            let (name, _) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Proposals, name, ".script resume <name>").await?
            else {
                return Ok(());
            };
            if script.runner == "userbot:active" && script.active_confirmed_at.is_none() {
                send_active_elevated_confirmation(runner, origin, &script, "activate_userbot_active").await?;
                return Ok(());
            }
            let active = runner.approve_script(script.id).await?;
            let _ = runner
                .control_bot
                .send(
                    ControlTopic::Proposals,
                    Some(origin),
                    &format!(
                        "▶️ Resumed <code>{}</code> (runner: <code>{}</code>{}).",
                        escape_html(&active.name),
                        escape_html(&active.runner),
                        if active.is_shadow() { ", shadow" } else { "" }
                    ),
                    None,
                )
                .await?;
            Ok(())
        }
        "runner" => {
            let (name, target_raw) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Proposals, name, ".script runner <name> <userbot:silent|userbot:active|bot:<alias>>").await?
            else {
                return Ok(());
            };
            handle_script_runner_migration(runner, origin, &script, target_raw.trim()).await
        }
        "del" | "delete" => {
            let (name, _) = split_first_arg(rest);
            let Some(script) =
                resolve_explicit_script(runner, origin, ControlTopic::Proposals, name, ".script del <name>").await?
            else {
                return Ok(());
            };
            handle_script_delete_request(runner, origin, &script).await
        }
        other => {
            let _ = runner
                .control_bot
                .send(
                    ControlTopic::Proposals,
                    Some(origin),
                    &format!(
                        "❓ Unknown subcommand <code>.script {}</code>. Send <code>.help script</code> for valid commands.",
                        escape_html(other)
                    ),
                    None,
                )
                .await?;
            Ok(())
        }
    }
}

fn split_first_arg(s: &str) -> (Option<&str>, &str) {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return (None, "");
    }
    let mut it = trimmed.splitn(2, char::is_whitespace);
    let first = it.next().filter(|x| !x.is_empty());
    let rest = it.next().unwrap_or("").trim();
    (first, rest)
}

/// Enforces Explicit Script Targeting: never guesses `<name>`. If omitted or invalid,
/// sends the valid script names for the originating chat/topic to Control Bot and returns `Ok(None)`.
async fn resolve_explicit_script(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    topic: ControlTopic,
    maybe_name: Option<&str>,
    usage: &str,
) -> Result<Option<ScriptRow>> {
    if let Some(name) = maybe_name {
        if let Some(found) = runner.db.get_script_by_name(name).await? {
            return Ok(Some(found));
        }
    }

    let local_scripts = runner
        .db
        .list_scripts_for_scope(origin.chat_id, origin.thread_id)
        .await
        .unwrap_or_default();
    let all_scripts = runner.db.list_scripts().await.unwrap_or_default();

    let mut lines = vec![match maybe_name {
        Some(bad) => format!(
            "❌ Script <code>{}</code> not found.\nUsage: <code>{}</code>",
            escape_html(bad),
            escape_html(usage)
        ),
        None => format!(
            "❌ Explicit script <code>&lt;name&gt;</code> is required (never inferred).\nUsage: <code>{}</code>",
            escape_html(usage)
        ),
    }];

    if !local_scripts.is_empty() {
        lines.push("\n<b>Whitelisted in this chat/topic:</b>".into());
        for s in &local_scripts {
            lines.push(format!(
                "• <code>{}</code> — <code>{}</code> [{}]",
                escape_html(&s.name),
                escape_html(&s.runner),
                escape_html(&s.status)
            ));
        }
    } else if !all_scripts.is_empty() {
        lines.push("\n<b>All configured scripts:</b>".into());
        for s in all_scripts.iter().take(15) {
            lines.push(format!(
                "• <code>{}</code> — <code>{}</code> [{}]",
                escape_html(&s.name),
                escape_html(&s.runner),
                escape_html(&s.status)
            ));
        }
    } else {
        lines.push("\n<i>No scripts created yet. Use <code>.script new &lt;prompt&gt;</code>.</i>".into());
    }

    let _ = runner
        .control_bot
        .send(topic, Some(origin), &lines.join("\n"), None)
        .await?;
    Ok(None)
}

async fn handle_script_new(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    prompt: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<()> {
    if prompt.is_empty() {
        let _ = runner
            .control_bot
            .send(
                ControlTopic::Proposals,
                Some(origin),
                "❓ Usage: <code>.script new &lt;description of automation&gt;</code>",
                None,
            )
            .await?;
        return Ok(());
    }

    let progress_id = runner
        .control_bot
        .send(
            ControlTopic::Proposals,
            Some(origin),
            "⏳ <b>Planning automation with Tier 2 (Anthropic) &amp; scanning local samples via Tier 1 (Hetzner)...</b>",
            None,
        )
        .await?;

    let res = match create_script_proposal(
        &runner.db,
        &runner.llm,
        origin.chat_id,
        origin.thread_id,
        prompt,
        replied_msg,
    )
    .await
    {
        Ok(r) => r,
        Err(err) => {
            let _ = runner
                .control_bot
                .edit(
                    ControlTopic::Proposals,
                    progress_id,
                    Some(origin),
                    &format!("❌ <b>Planning failed:</b> <code>{}</code>", escape_html(&err.to_string())),
                    None,
                )
                .await;
            return Ok(());
        }
    };

    // Determine initial target runner (validate against available worker bots)
    let workers = runner.worker_pool.active_aliases().await;
    let initial_runner = pick_initial_runner(&res.spec, &workers);
    let proposal = runner
        .db
        .set_proposal_v2_meta(
            res.proposal.id,
            &initial_runner,
            origin.msg_id.map(|m| m as i64),
            runner.control_bot.topic_thread_id(ControlTopic::Proposals).await,
        )
        .await?;

    // Tier 1 Private Gatekeeper: select minimal representative samples & redact sensitive info locally
    let (proposal, redactions) = match discover_and_sanitize_samples_tier1(
        &runner.db,
        &runner.tg,
        &runner.llm,
        proposal.id,
        None,
        None,
    )
    .await
    {
        Ok((updated, _samples, reds)) => (updated, reds),
        Err(err) => {
            tracing::warn!(proposal_id = proposal.id, error = %err, "Tier 1 sample discovery skipped");
            (proposal, Vec::new())
        }
    };

    let (card, kb) = format_proposal_control_card(&proposal, &workers, &redactions);
    let _ = runner
        .control_bot
        .edit(
            ControlTopic::Proposals,
            progress_id,
            Some(origin),
            &card,
            Some(&kb),
        )
        .await;
    let _ = runner
        .db
        .set_proposal_bot_msg(proposal.id, progress_id as i64)
        .await;
    Ok(())
}

fn pick_initial_runner(
    spec: &crate::generator::NaturalProposalSpec,
    active_workers: &[String],
) -> String {
    if let Some(ref rec) = spec.recommended_runner {
        let r = rec.trim();
        if r == "userbot:silent" || r == "userbot:active" {
            return r.to_string();
        }
        if let Some(alias) = r.strip_prefix("bot:") {
            if active_workers.iter().any(|w| w.eq_ignore_ascii_case(alias)) {
                return format!("bot:{}", alias.to_lowercase());
            }
        }
    }
    let needs_public = spec
        .capabilities
        .iter()
        .any(|c| c.eq_ignore_ascii_case("send_message") || c.eq_ignore_ascii_case("react"));
    if !needs_public {
        "userbot:silent".to_string()
    } else if let Some(first_bot) = active_workers.first() {
        format!("bot:{first_bot}")
    } else {
        "userbot:active".to_string()
    }
}

pub fn format_proposal_control_card(
    proposal: &ProposalRow,
    active_workers: &[String],
    redactions: &[String],
) -> (String, InlineKeyboard) {
    let mut lines = vec![
        format!(
            "📋 <b>Proposal #P{}</b> · runner: <code>{}</code>",
            proposal.id,
            escape_html(&proposal.target_runner)
        ),
        String::new(),
        escape_html(&truncate_chars(&proposal.proposal_markdown, 1500)),
    ];

    if proposal.target_runner == "userbot:active" {
        lines.push(String::from(
            "\n⚠️ <b>Elevated Safeguards (userbot:active):</b> requires 2-step confirmation, starts in <b>Shadow Mode</b>, ignores outgoing msgs, enforces hard rate limits.",
        ));
    }

    let samples = parse_proposal_context_samples(proposal);
    let plan = parse_proposal_retrieval_plan(proposal);
    let has_pending_ctx =
        proposal.context_consent_status == "awaiting_confirmation" && !samples.is_empty();

    if has_pending_ctx {
        let q_note = plan
            .as_ref()
            .filter(|p| !p.queries.is_empty())
            .map(|p| format!(" · queries: <code>{}</code>", escape_html(&p.queries.join(", "))))
            .unwrap_or_default();
        let red_note = if redactions.is_empty() {
            String::new()
        } else {
            format!(" · redacted: <i>{}</i>", escape_html(&redactions.join(", ")))
        };
        let preview: Vec<String> = samples
            .iter()
            .take(6)
            .map(|s| {
                format!(
                    "• [{}] {}: {}",
                    escape_html(&s.chat_title),
                    escape_html(&s.sender_name),
                    escape_html(&truncate_chars(&s.text, 120))
                )
            })
            .collect();
        lines.push(format!(
            "\n🔒 <b>Tier 1 Privacy Gate — {} sanitized sample(s) ready{q_note}{red_note}</b>\n\
            <i>Zero chat messages reach Anthropic until you approve below.</i>\n\
            <blockquote expandable>{}</blockquote>",
            samples.len(),
            preview.join("\n")
        ));
    } else if proposal.context_consent_status == "approved" && !samples.is_empty() {
        lines.push(format!(
            "\n✅ <b>{} sanitized sample(s) approved</b> for Tier 2 engineering &amp; harness replay.",
            samples.len()
        ));
    }

    lines.push("\n<i>Reply in this topic to steer the plan, or use the buttons below.</i>".into());

    let mut rows = Vec::new();
    if has_pending_ctx {
        rows.push(vec![
            InlineButton::callback("✅ Approve Samples & Refine", format!("prop:allowctx:{}", proposal.id)),
            InlineButton::callback("✖️ Deny Samples", format!("prop:denyctx:{}", proposal.id)),
        ]);
    }

    // Runner selection row
    let mut runner_row = vec![
        InlineButton::callback(
            if proposal.target_runner == "userbot:silent" { "• silent •" } else { "🔇 silent" },
            format!("prop:runner:{}:userbot:silent", proposal.id),
        ),
        InlineButton::callback(
            if proposal.target_runner == "userbot:active" { "• active •" } else { "⚡ active" },
            format!("prop:runner:{}:userbot:active", proposal.id),
        ),
    ];
    for alias in active_workers.iter().take(3) {
        let r = format!("bot:{alias}");
        runner_row.push(InlineButton::callback(
            if proposal.target_runner == r {
                format!("• bot:{alias} •")
            } else {
                format!("🤖 bot:{alias}")
            },
            format!("prop:runner:{}:{}", proposal.id, r),
        ));
    }
    rows.push(runner_row);

    // Build / cancel row
    if has_pending_ctx {
        rows.push(vec![
            InlineButton::callback("🚀 Approve Samples & Build", format!("prop:okctx:{}", proposal.id)),
            InlineButton::callback("🚀 Build Without Samples", format!("prop:ok:{}", proposal.id)),
            InlineButton::callback("✖️ Cancel", format!("prop:no:{}", proposal.id)),
        ]);
    } else {
        rows.push(vec![
            InlineButton::callback("🚀 Build & Self-Test", format!("prop:ok:{}", proposal.id)),
            InlineButton::callback("✖️ Cancel", format!("prop:no:{}", proposal.id)),
        ]);
    }

    (lines.join("\n"), InlineKeyboard::new(rows))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PendingScriptEditPayload {
    instruction: String,
    samples: Vec<ContextSampleMessage>,
    redactions: Vec<String>,
    origin: OriginRef,
}

async fn handle_script_edit(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    script: &ScriptRow,
    changes: &str,
    replied_msg: Option<&TgMessage>,
) -> Result<()> {
    let progress_id = runner
        .control_bot
        .send(
            ControlTopic::Proposals,
            Some(origin),
            &format!(
                "🔒 <b>Tier 1 (Hetzner) scanning &amp; sanitizing chat messages for <code>{}</code> (v{})...</b>",
                escape_html(&script.name),
                script.version
            ),
            None,
        )
        .await?;

    let origin_scope = Some(ScriptScope {
        chat_id: origin.chat_id,
        thread_id: origin.thread_id,
    });
    let tier1_res = match discover_and_sanitize_samples_for_script_edit_tier1(
        &runner.db,
        &runner.tg,
        &runner.llm,
        script,
        origin_scope,
        changes,
        replied_msg,
    )
    .await
    {
        Ok(res) => res,
        Err(err) => {
            tracing::warn!(
                script_id = script.id,
                error = %err,
                "Tier 1 edit sample discovery failed; proceeding without chat samples"
            );
            crate::generator::ScriptEditTier1Result {
                fetched_count: 0,
                samples: Vec::new(),
                redactions: Vec::new(),
            }
        }
    };

    if !tier1_res.samples.is_empty() {
        let payload = PendingScriptEditPayload {
            instruction: changes.to_string(),
            samples: tier1_res.samples.clone(),
            redactions: tier1_res.redactions.clone(),
            origin: origin.clone(),
        };
        let payload_json = serde_json::to_string(&payload)?;
        let conf = runner
            .db
            .create_confirmation("script_edit", script.id, &payload_json)
            .await?;
        let _ = runner
            .db
            .set_confirmation_msg_id(conf.id, progress_id as i64)
            .await;

        let red_note = if tier1_res.redactions.is_empty() {
            String::new()
        } else {
            format!(
                " · redacted: <i>{}</i>",
                escape_html(&tier1_res.redactions.join(", "))
            )
        };
        let preview: Vec<String> = tier1_res
            .samples
            .iter()
            .take(6)
            .map(|s| {
                format!(
                    "• [{}] {}: {}",
                    escape_html(&s.chat_title),
                    escape_html(&s.sender_name),
                    escape_html(&truncate_chars(&s.text, 120))
                )
            })
            .collect();
        let body = format!(
            "✏️ <b>Edit Request: <code>{}</code> (v{})</b>\n\
            Changes: <i>{}</i>\n\n\
            🔒 <b>Tier 1 (Hetzner) Privacy Gate — {} msg(s) scanned → {} sanitized sample(s) ready{red_note}</b>\n\
            <i>Zero chat messages reach Anthropic until you approve below.</i>\n\
            <blockquote expandable>{}</blockquote>",
            escape_html(&script.name),
            script.version,
            escape_html(&truncate_chars(changes, 300)),
            tier1_res.fetched_count,
            tier1_res.samples.len(),
            preview.join("\n")
        );
        let kb = InlineKeyboard::new(vec![
            vec![
                InlineButton::callback(
                    "🚀 Approve Samples & Revise",
                    format!("edit:okctx:{}", conf.id),
                ),
                InlineButton::callback(
                    "🚀 Revise Without Samples",
                    format!("edit:ok:{}", conf.id),
                ),
            ],
            vec![InlineButton::callback(
                "✖️ Cancel",
                format!("edit:cancel:{}", conf.id),
            )],
        ]);
        let _ = runner
            .control_bot
            .edit(ControlTopic::Proposals, progress_id, Some(origin), &body, Some(&kb))
            .await;
        return Ok(());
    }

    let _ = runner
        .control_bot
        .edit(
            ControlTopic::Proposals,
            progress_id,
            Some(origin),
            &format!(
                "🔒 Tier 1 (Hetzner) found no chat messages to attach.\n⏳ <b>Revising <code>{}</code> (v{}) with Tier 2 (Anthropic)...</b>",
                escape_html(&script.name),
                script.version
            ),
            None,
        )
        .await;

    execute_script_edit_tier2(runner, origin, progress_id, script, changes, &[]).await
}

async fn execute_script_edit_tier2(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    progress_id: i32,
    script: &ScriptRow,
    changes: &str,
    approved_samples: &[ContextSampleMessage],
) -> Result<()> {
    let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
    match revise_existing_script_with_samples(
        &runner.db,
        &runner.llm,
        Some(runner.tg.clone()),
        script.id,
        changes,
        None,
        approved_samples,
        &limits,
        runner.config.harness_max_attempts,
    )
    .await
    {
        Ok(res) => {
            let sample_note = if approved_samples.is_empty() {
                String::new()
            } else {
                format!(" · {} sanitized sample(s)", approved_samples.len())
            };
            let body = format!(
                "✅ <b>Draft ready: <code>{}</code> v{}</b>\n\
                Runner: <code>{}</code>{} · Harness: {}{sample_note}\n\n\
                {}",
                escape_html(&res.script.name),
                res.script.version,
                escape_html(&res.script.runner),
                if res.script.is_shadow() { " (shadow)" } else { "" },
                if res.harness.passed { "✅ passed" } else { "⚠️ check logs" },
                escape_html(&res.script.description)
            );
            let kb = InlineKeyboard::new(vec![vec![
                InlineButton::callback(
                    format!("▶️ Activate v{}", res.script.version),
                    format!("script:activate:{}", res.script.id),
                ),
                InlineButton::callback(
                    format!("⏪ Rollback to v{}", script.version),
                    format!("fix:rollback:{}", res.script.id),
                ),
            ]]);
            let _ = runner
                .control_bot
                .edit(ControlTopic::Proposals, progress_id, Some(origin), &body, Some(&kb))
                .await;
        }
        Err(err) => {
            let _ = runner
                .control_bot
                .edit(
                    ControlTopic::Proposals,
                    progress_id,
                    Some(origin),
                    &format!("❌ <b>Revision failed:</b> <code>{}</code>", escape_html(&err.to_string())),
                    None,
                )
                .await;
        }
    }
    Ok(())
}

async fn handle_script_check(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    script: &ScriptRow,
    target_msg: &TgMessage,
    note: &str,
) -> Result<()> {
    let progress_id = runner
        .control_bot
        .send(
            ControlTopic::Logs,
            Some(origin),
            &format!(
                "⏳ <b>Dry-run checking <code>{}</code> on msg #{}...</b>",
                escape_html(&script.name),
                target_msg.id
            ),
            None,
        )
        .await?;

    let limits = runner.sandbox_limits(runner.config.script_hook_timeout_secs);
    let note_opt = if note.is_empty() { None } else { Some(note) };
    match self_check_script_on_message(
        &runner.db,
        &runner.llm,
        runner.tg.clone(),
        script,
        target_msg,
        note_opt,
        &limits,
    )
    .await
    {
        Ok(res) => {
            let badge = match res.verdict.as_str() {
                "pass" => "✅ PASS",
                "mismatch" => "⚠️ MISMATCH",
                _ => "❌ ERROR",
            };
            let actions_str = if res.replay.actions.is_empty() {
                "(no actions)".to_string()
            } else {
                res.replay
                    .actions
                    .iter()
                    .map(|a| format!("• {}", escape_html(&a.summary)))
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            let body = format!(
                "🔬 <b>Self-Check: <code>{}</code></b> · {badge} (<i>{} ms, isolated dry-run</i>)\n\
                <b>Expected:</b> {}\n\
                <b>Actual:</b> {}\n\
                <b>Simulated actions:</b>\n{actions_str}{}",
                escape_html(&script.name),
                res.replay.duration_ms,
                escape_html(&truncate_chars(&res.expected, 300)),
                escape_html(&truncate_chars(&res.actual, 300)),
                if res.diagnosis.is_empty() {
                    String::new()
                } else {
                    format!("\n<b>Diagnosis:</b> {}", escape_html(&truncate_chars(&res.diagnosis, 360)))
                }
            );
            let kb = res.fix_proposal.as_ref().map(|fp| {
                InlineKeyboard::new(vec![vec![
                    InlineButton::callback("✅ Apply Proposed Fix", format!("fix:apply:{}", fp.id)),
                    InlineButton::callback("✖️ Dismiss", format!("fix:dismiss:{}", fp.id)),
                ]])
            });
            let _ = runner
                .control_bot
                .edit(ControlTopic::Logs, progress_id, Some(origin), &body, kb.as_ref())
                .await;
        }
        Err(err) => {
            let _ = runner
                .control_bot
                .edit(
                    ControlTopic::Logs,
                    progress_id,
                    Some(origin),
                    &format!("❌ <b>Check failed:</b> <code>{}</code>", escape_html(&err.to_string())),
                    None,
                )
                .await;
        }
    }
    Ok(())
}

async fn handle_script_logs(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    script: &ScriptRow,
) -> Result<()> {
    let runs = runner.db.list_script_runs(script.id, 10).await?;
    let mut lines = vec![format!(
        "📜 <b>Logs for <code>{}</code></b> (v{}, <code>{}</code>, <b>{}</b>{})",
        escape_html(&script.name),
        script.version,
        escape_html(&script.runner),
        escape_html(&script.status),
        if script.is_shadow() { ", shadow" } else { "" }
    )];
    if runs.is_empty() {
        lines.push("<i>No executions recorded yet.</i>".into());
    } else {
        for r in runs {
            let icon = if r.status == "ok" { "✅" } else { "❌" };
            let err_part = r
                .error_message
                .as_deref()
                .map(|e| format!(" — <code>{}</code>", escape_html(&truncate_chars(e, 120))))
                .unwrap_or_default();
            lines.push(format!(
                "{icon} #{} {} ({}ms){err_part}",
                r.id,
                escape_html(&r.trigger_source),
                r.duration_ms
            ));
        }
    }
    if let Some(ref url) = runner.config.dashboard_public_url {
        lines.push(format!(
            "\n🌐 <a href=\"{}\">Open in Web Dashboard</a>",
            escape_html(url)
        ));
    }
    let _ = runner
        .control_bot
        .send(ControlTopic::Logs, Some(origin), &lines.join("\n"), None)
        .await?;
    Ok(())
}

async fn handle_script_rollback(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    script: &ScriptRow,
    ver_str: &str,
) -> Result<()> {
    let target_ver = if !ver_str.trim().is_empty() {
        match ver_str.trim().trim_start_matches('v').parse::<i64>() {
            Ok(v) if v > 0 => v,
            _ => {
                let _ = runner
                    .control_bot
                    .send(
                        ControlTopic::Alerts,
                        Some(origin),
                        "❌ Invalid version number. Usage: <code>.script rollback &lt;name&gt; [version]</code>",
                        None,
                    )
                    .await?;
                return Ok(());
            }
        }
    } else if script.version > 1 {
        script.version - 1
    } else {
        let _ = runner
            .control_bot
            .send(
                ControlTopic::Alerts,
                Some(origin),
                &format!("ℹ️ <code>{}</code> is already at v1; no previous version to roll back to.", escape_html(&script.name)),
                None,
            )
            .await?;
        return Ok(());
    };

    let rolled = runner
        .db
        .rollback_script_to_version(script.id, target_ver)
        .await?;
    let _ = runner.approve_script(rolled.id).await;
    let _ = runner
        .control_bot
        .send(
            ControlTopic::Alerts,
            Some(origin),
            &format!(
                "⏪ Rolled back <code>{}</code> to v{target_ver} (now saved as v{}).",
                escape_html(&rolled.name),
                rolled.version
            ),
            None,
        )
        .await?;
    Ok(())
}

async fn handle_script_list(runner: &Arc<Runner>, origin: &OriginRef, rest: &str) -> Result<()> {
    let show_all = rest.trim().eq_ignore_ascii_case("all");
    let scripts = if show_all {
        runner.db.list_scripts().await?
    } else {
        runner
            .db
            .list_scripts_for_scope(origin.chat_id, origin.thread_id)
            .await?
    };

    let title = if show_all {
        "📋 <b>All Scripts</b>"
    } else {
        "📋 <b>Scripts Whitelisted in This Chat/Topic</b>"
    };
    let mut lines = vec![title.to_string()];
    if scripts.is_empty() {
        lines.push("<i>None.</i>".into());
    } else {
        for s in scripts {
            let dot = match s.status.as_str() {
                "active" => "🟢",
                "paused" => "⏸️",
                "errored" => "🔴",
                _ => "📝",
            };
            lines.push(format!(
                "{dot} <code>{}</code> (v{}) · <code>{}</code> · <b>{}</b>{}",
                escape_html(&s.name),
                s.version,
                escape_html(&s.runner),
                escape_html(&s.status),
                if s.is_shadow() { " · 👻 shadow" } else { "" }
            ));
        }
    }
    let _ = runner
        .control_bot
        .send(ControlTopic::Logs, Some(origin), &lines.join("\n"), None)
        .await?;
    Ok(())
}

async fn handle_script_runner_migration(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    script: &ScriptRow,
    target: &str,
) -> Result<()> {
    if target.is_empty() {
        let workers = runner.worker_pool.active_aliases().await;
        let opts = if workers.is_empty() {
            "userbot:silent, userbot:active".to_string()
        } else {
            format!(
                "userbot:silent, userbot:active, {}",
                workers
                    .iter()
                    .map(|a| format!("bot:{a}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let _ = runner
            .control_bot
            .send(
                ControlTopic::Proposals,
                Some(origin),
                &format!(
                    "❓ Usage: <code>.script runner {} &lt;target&gt;</code>\nAvailable targets: <code>{}</code>",
                    escape_html(&script.name),
                    escape_html(&opts)
                ),
                None,
            )
            .await?;
        return Ok(());
    }

    let caps = parse_capabilities(&script.capabilities())?;
    if let Err(err) = validate_runner_and_capabilities(target, &caps) {
        let _ = runner
            .control_bot
            .send(
                ControlTopic::Proposals,
                Some(origin),
                &format!("🚫 <b>Migration rejected:</b> {}", escape_html(&err.to_string())),
                None,
            )
            .await?;
        return Ok(());
    }

    if let Some(alias) = target.strip_prefix("bot:") {
        if runner.db.get_worker_bot(alias).await?.is_none() {
            let _ = runner
                .control_bot
                .send(
                    ControlTopic::Proposals,
                    Some(origin),
                    &format!(
                        "❌ Worker bot <code>bot:{}</code> is not registered yet. Add it in the Web Dashboard (Worker Bots) or <code>WORKER_BOTS</code>.",
                        escape_html(alias)
                    ),
                    None,
                )
                .await?;
            return Ok(());
        }
        let updated = runner
            .db
            .set_script_runner(script.id, target, false, false)
            .await?;
        let _ = runner
            .control_bot
            .send(
                ControlTopic::Proposals,
                Some(origin),
                &format!(
                    "✅ Migrated <code>{}</code> to <code>{}</code> (shadow mode off).",
                    escape_html(&updated.name),
                    escape_html(&updated.runner)
                ),
                None,
            )
            .await?;
        return Ok(());
    }

    if target == "userbot:active" {
        send_active_elevated_confirmation(runner, origin, script, "migrate_runner_active").await?;
        return Ok(());
    }

    // userbot:silent (already validated above to have no send_message/react)
    let updated = runner
        .db
        .set_script_runner(script.id, "userbot:silent", false, false)
        .await?;
    let _ = runner
        .control_bot
        .send(
            ControlTopic::Proposals,
            Some(origin),
            &format!(
                "✅ Migrated <code>{}</code> to <code>userbot:silent</code> (passive observer).",
                escape_html(&updated.name)
            ),
            None,
        )
        .await?;
    Ok(())
}

async fn send_active_elevated_confirmation(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    script: &ScriptRow,
    kind: &str,
) -> Result<()> {
    let scopes = runner.db.list_script_scopes(script.id).await.unwrap_or_default();
    let payload = serde_json::json!({ "target_runner": "userbot:active" }).to_string();
    let conf = runner
        .db
        .create_confirmation(kind, script.id, &payload)
        .await?;

    let card = format!(
        "⚠️ <b>Elevated Risk Review — <code>userbot:active</code></b>\n\n\
        Script: <code>{}</code> (v{})\n\
        Trigger: <code>{}</code>\n\
        Capabilities: <code>{}</code>\n\
        Whitelisted chats/topics: <b>{}</b>\n\n\
        <b>Mandatory Safeguards:</b>\n\
        • Acts as your personal account\n\
        • Starts in <b>Shadow Mode</b> (outputs diverted to Shadow Output until promoted)\n\
        • Anti-loop enabled (ignores your own outgoing messages)\n\
        • Hard rate limits &amp; cooldowns auto-pause on breach\n\n\
        Confirm that you acknowledge this script will operate under <code>userbot:active</code>:",
        escape_html(&script.name),
        script.version,
        escape_html(&script.trigger_kind),
        escape_html(&script.capabilities().join(", ")),
        scopes.len()
    );
    let kb = InlineKeyboard::new(vec![vec![
        InlineButton::callback(
            "⚠️ Confirm Act As Owner (Shadow Mode)",
            format!("confirm:active:{}", conf.id),
        ),
        InlineButton::callback("✖️ Cancel", format!("confirm:cancel:{}", conf.id)),
    ]]);
    let mid = runner
        .control_bot
        .send(ControlTopic::Proposals, Some(origin), &card, Some(&kb))
        .await?;
    let _ = runner.db.set_confirmation_msg_id(conf.id, mid as i64).await;
    Ok(())
}

async fn handle_script_delete_request(
    runner: &Arc<Runner>,
    origin: &OriginRef,
    script: &ScriptRow,
) -> Result<()> {
    // 1. Immediately disable the script without touching its private data store
    runner.db.set_script_status(script.id, "paused").await?;
    let conf = runner
        .db
        .create_confirmation("delete_script_data", script.id, "{}")
        .await?;

    let card = format!(
        "🛑 <b>Disabled <code>{}</code></b> (paused; will no longer run).\n\n\
        Do you also want to permanently delete this script and its private data store (<code>script_{}.db</code> + KV)?",
        escape_html(&script.name),
        script.id
    );
    let kb = InlineKeyboard::new(vec![vec![
        InlineButton::callback(
            "🗑️ Delete Script & Private Data",
            format!("del:data:{}", conf.id),
        ),
        InlineButton::callback("📦 Keep Disabled & Preserve Data", format!("del:keep:{}", conf.id)),
    ]]);
    let mid = runner
        .control_bot
        .send(ControlTopic::Proposals, Some(origin), &card, Some(&kb))
        .await?;
    let _ = runner.db.set_confirmation_msg_id(conf.id, mid as i64).await;
    Ok(())
}

// ── Control Bot Interactive Callback & Topic Reply Handler ───────────────

pub async fn handle_control_bot_update(runner: &Arc<Runner>, update: BotUpdate) {
    let Some(owner_id) = runner.control_bot.owner_id().await else {
        return;
    };

    if let Some(cb) = update.callback_query {
        if cb.from.id != owner_id {
            runner
                .control_bot
                .answer_callback(&cb.id, Some("Unauthorized"))
                .await;
            return;
        }
        let data = cb.data.as_deref().unwrap_or("");
        let msg_id = cb.message.as_ref().map(|m| m.message_id);
        handle_control_callback(runner, &cb.id, msg_id, data).await;
        return;
    }

    if let Some(msg) = update.message {
        if msg.from.as_ref().map(|u| u.id) != Some(owner_id) {
            return;
        }
        let text = msg.effective_text();
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed == "/start" {
            return;
        }

        // Steering replies inside Proposals & Planning topic
        let prop_topic = runner
            .control_bot
            .topic_thread_id(ControlTopic::Proposals)
            .await;
        let in_proposals = match (prop_topic, msg.message_thread_id) {
            (Some(pt), Some(mt)) => pt == mt,
            (None, _) => true,
            _ => false,
        };
        if in_proposals {
            if let Ok(proposals) = runner.db.list_proposals(10).await {
                if let Some(pending) = proposals
                    .into_iter()
                    .find(|p| matches!(p.status.as_str(), "pending" | "steering"))
                {
                    let origin = OriginRef {
                        chat_id: pending.chat_id,
                        thread_id: pending.thread_id,
                        msg_id: pending.origin_msg_id.map(|m| m as i32),
                    };
                    let progress = runner
                        .control_bot
                        .send(
                            ControlTopic::Proposals,
                            Some(&origin),
                            &format!("⏳ <b>Steering Proposal #P{} with Tier 2 (Anthropic)...</b>", pending.id),
                            None,
                        )
                        .await
                        .ok();
                    match steer_script_proposal(&runner.db, &runner.llm, pending.id, trimmed, None)
                        .await
                    {
                        Ok(res) => {
                            let workers = runner.worker_pool.active_aliases().await;
                            let (card, kb) =
                                format_proposal_control_card(&res.proposal, &workers, &[]);
                            if let Some(pid) = progress {
                                let _ = runner
                                    .control_bot
                                    .edit(ControlTopic::Proposals, pid, Some(&origin), &card, Some(&kb))
                                    .await;
                            }
                        }
                        Err(err) => {
                            if let Some(pid) = progress {
                                let _ = runner
                                    .control_bot
                                    .edit(
                                        ControlTopic::Proposals,
                                        pid,
                                        Some(&origin),
                                        &format!("❌ Steering failed: <code>{}</code>", escape_html(&err.to_string())),
                                        None,
                                    )
                                    .await;
                            }
                        }
                    }
                }
            }
        }
    }
}

async fn handle_control_callback(
    runner: &Arc<Runner>,
    cb_id: &str,
    msg_id: Option<i32>,
    data: &str,
) {
    let parts: Vec<&str> = data.split(':').collect();
    match parts.as_slice() {
        ["help", "tab", tab] => {
            runner.control_bot.answer_callback(cb_id, None).await;
            if let Some(mid) = msg_id {
                let (html, kb) = render_help_tab(tab);
                let _ = runner
                    .control_bot
                    .edit(ControlTopic::Ask, mid, None, &html, Some(&kb))
                    .await;
            }
        }
        ["prop", "allowctx", pid_s] => {
            let Ok(pid) = pid_s.parse::<i64>() else {
                return;
            };
            runner
                .control_bot
                .answer_callback(cb_id, Some("Approved! Refining proposal with Tier 2..."))
                .await;
            let origin = proposal_origin(runner, pid).await;
            match approve_and_refine_proposal_context(&runner.db, &runner.llm, pid, None).await {
                Ok((refined, count)) => {
                    let workers = runner.worker_pool.active_aliases().await;
                    let (card, kb) = format_proposal_control_card(&refined.proposal, &workers, &[]);
                    let body = format!("✅ <b>Approved {count} sanitized sample(s) &amp; refined plan</b>\n\n{card}");
                    let _ = runner
                        .control_bot
                        .send(ControlTopic::Proposals, origin.as_ref(), &body, Some(&kb))
                        .await;
                }
                Err(err) => {
                    let _ = runner
                        .control_bot
                        .send(
                            ControlTopic::Proposals,
                            origin.as_ref(),
                            &format!("❌ <code>{}</code>", escape_html(&err.to_string())),
                            None,
                        )
                        .await;
                }
            }
        }
        ["prop", "denyctx", pid_s] => {
            let Ok(pid) = pid_s.parse::<i64>() else {
                return;
            };
            runner
                .control_bot
                .answer_callback(cb_id, Some("Samples discarded"))
                .await;
            if let Ok(updated) = deny_proposal_context(&runner.db, pid).await {
                let workers = runner.worker_pool.active_aliases().await;
                let (card, kb) = format_proposal_control_card(&updated, &workers, &[]);
                if let Some(mid) = msg_id {
                    let origin = proposal_origin(runner, pid).await;
                    let _ = runner
                        .control_bot
                        .edit(ControlTopic::Proposals, mid, origin.as_ref(), &card, Some(&kb))
                        .await;
                }
            }
        }
        ["prop", "runner", pid_s, r1, r2] => {
            let Ok(pid) = pid_s.parse::<i64>() else {
                return;
            };
            let new_runner = format!("{r1}:{r2}");
            runner
                .control_bot
                .answer_callback(cb_id, Some(&format!("Runner set to {new_runner}")))
                .await;
            if let Ok(updated) = runner
                .db
                .set_proposal_v2_meta(pid, &new_runner, None, None)
                .await
            {
                let workers = runner.worker_pool.active_aliases().await;
                let (card, kb) = format_proposal_control_card(&updated, &workers, &[]);
                if let Some(mid) = msg_id {
                    let origin = proposal_origin(runner, pid).await;
                    let _ = runner
                        .control_bot
                        .edit(ControlTopic::Proposals, mid, origin.as_ref(), &card, Some(&kb))
                        .await;
                }
            }
        }
        ["prop", action @ ("ok" | "okctx"), pid_s] => {
            let Ok(pid) = pid_s.parse::<i64>() else {
                return;
            };
            runner
                .control_bot
                .answer_callback(cb_id, Some("Building & self-testing with Tier 2..."))
                .await;
            let origin = proposal_origin(runner, pid).await;
            if *action == "okctx" {
                let _ = crate::generator::approve_proposal_context(&runner.db, pid, None).await;
            }
            let progress = runner
                .control_bot
                .send(
                    ControlTopic::Proposals,
                    origin.as_ref(),
                    &format!("⏳ <b>Building &amp; self-testing Proposal #P{pid} with Tier 2 (Anthropic)...</b>"),
                    None,
                )
                .await
                .ok();
            let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
            match implement_proposal(
                &runner.db,
                &runner.llm,
                Some(runner.tg.clone()),
                pid,
                runner.config.script_max_writes_per_run,
                &limits,
                runner.config.harness_max_attempts,
            )
            .await
            {
                Ok(built) => {
                    let s = &built.script;
                    let is_active_runner = s.runner == "userbot:active";
                    let body = format!(
                        "🎉 <b>Built <code>{}</code> (v{})</b>\n\
                        Runner: <code>{}</code>{} · Harness: {}\n\n\
                        {}",
                        escape_html(&s.name),
                        s.version,
                        escape_html(&s.runner),
                        if s.is_shadow() { " (shadow-first)" } else { "" },
                        if built.harness.passed { "✅ passed" } else { "⚠️ warnings" },
                        escape_html(&s.description)
                    );
                    let kb = if is_active_runner {
                        let conf = runner
                            .db
                            .create_confirmation("activate_userbot_active", s.id, "{}")
                            .await
                            .ok();
                        let cid = conf.map(|c| c.id).unwrap_or(0);
                        InlineKeyboard::new(vec![vec![
                            InlineButton::callback(
                                "⚠️ Confirm Act As Owner (Start in Shadow)",
                                format!("confirm:active:{cid}"),
                            ),
                            InlineButton::callback("✖️ Keep Draft", format!("confirm:cancel:{cid}")),
                        ]])
                    } else {
                        InlineKeyboard::new(vec![vec![InlineButton::callback(
                            "▶️ Activate Script",
                            format!("script:activate:{}", s.id),
                        )]])
                    };
                    if let Some(prog_id) = progress {
                        let _ = runner
                            .control_bot
                            .edit(
                                ControlTopic::Proposals,
                                prog_id,
                                origin.as_ref(),
                                &body,
                                Some(&kb),
                            )
                            .await;
                    }
                }
                Err(err) => {
                    if let Some(prog_id) = progress {
                        let _ = runner
                            .control_bot
                            .edit(
                                ControlTopic::Proposals,
                                prog_id,
                                origin.as_ref(),
                                &format!("❌ <b>Build failed:</b> <code>{}</code>", escape_html(&err.to_string())),
                                None,
                            )
                            .await;
                    }
                }
            }
        }
        ["prop", "no", pid_s] => {
            if let Ok(pid) = pid_s.parse::<i64>() {
                let _ = runner.db.set_proposal_status(pid, "denied").await;
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Proposal cancelled"))
                    .await;
                if let Some(mid) = msg_id {
                    let _ = runner
                        .control_bot
                        .edit(
                            ControlTopic::Proposals,
                            mid,
                            None,
                            &format!("✖️ Proposal #P{pid} cancelled."),
                            None,
                        )
                        .await;
                }
            }
        }
        ["script", "activate", sid_s] => {
            let Ok(sid) = sid_s.parse::<i64>() else {
                return;
            };
            match runner.approve_script(sid).await {
                Ok(s) => {
                    runner
                        .control_bot
                        .answer_callback(cb_id, Some("Activated!"))
                        .await;
                    let _ = runner
                        .control_bot
                        .send(
                            ControlTopic::Proposals,
                            None,
                            &format!(
                                "🟢 Activated <code>{}</code> (v{}, <code>{}</code>).",
                                escape_html(&s.name),
                                s.version,
                                escape_html(&s.runner)
                            ),
                            None,
                        )
                        .await;
                }
                Err(err) => {
                    runner
                        .control_bot
                        .answer_callback(cb_id, Some(&truncate_chars(&err.to_string(), 140)))
                        .await;
                }
            }
        }
        ["confirm", "active", cid_s] => {
            let Ok(cid) = cid_s.parse::<i64>() else {
                return;
            };
            if let Ok(Some(conf)) = runner.db.get_confirmation(cid).await {
                let _ = runner.db.resolve_confirmation(cid, "approved").await;
                // Shadow-first default on userbot:active activation/migration!
                let _ = runner
                    .db
                    .set_script_runner(conf.script_id, "userbot:active", true, true)
                    .await;
                let _ = runner.approve_script(conf.script_id).await;
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Activated in Shadow Mode!"))
                    .await;
                let kb = InlineKeyboard::new(vec![vec![InlineButton::callback(
                    "🚀 Promote to Live Execution",
                    format!("shadow:promote:{}", conf.script_id),
                )]]);
                let _ = runner
                    .control_bot
                    .send(
                        ControlTopic::Shadow,
                        None,
                        &format!(
                            "👻 Script #{} is now active as <code>userbot:active</code> in <b>Shadow Mode</b>.\n\
                            Watch outputs here, then click below (or run <code>.script shadow &lt;name&gt;</code>) when ready to go live.",
                            conf.script_id
                        ),
                        Some(&kb),
                    )
                    .await;
            }
        }
        ["confirm", "cancel", cid_s] => {
            if let Ok(cid) = cid_s.parse::<i64>() {
                let _ = runner.db.resolve_confirmation(cid, "cancelled").await;
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Cancelled"))
                    .await;
            }
        }
        ["shadow", "promote", sid_s] => {
            if let Ok(sid) = sid_s.parse::<i64>() {
                if let Ok(s) = runner.db.set_script_shadow_mode(sid, false).await {
                    runner
                        .control_bot
                        .answer_callback(cb_id, Some("Promoted to live!"))
                        .await;
                    let _ = runner
                        .control_bot
                        .send(
                            ControlTopic::Shadow,
                            None,
                            &format!(
                                "🚀 Promoted <code>{}</code> from Shadow Mode to <b>live execution</b>.",
                                escape_html(&s.name)
                            ),
                            None,
                        )
                        .await;
                }
            }
        }
        ["fix", "apply", fid_s] => {
            let Ok(fid) = fid_s.parse::<i64>() else {
                return;
            };
            runner
                .control_bot
                .answer_callback(cb_id, Some("Testing & applying fix..."))
                .await;
            let limits = runner.sandbox_limits(runner.config.script_job_timeout_secs);
            match accept_and_apply_fix_proposal(
                &runner.db,
                &runner.llm,
                Some(runner.tg.clone()),
                fid,
                &limits,
                runner.config.harness_max_attempts,
            )
            .await
            {
                Ok(res) => {
                    let _ = runner
                        .control_bot
                        .send(
                            ControlTopic::Alerts,
                            None,
                            &format!(
                                "✅ Applied Fix #F{fid} → <code>{}</code> is now v{} (active).",
                                escape_html(&res.script.name),
                                res.script.version
                            ),
                            None,
                        )
                        .await;
                }
                Err(err) => {
                    let _ = runner
                        .control_bot
                        .send(
                            ControlTopic::Alerts,
                            None,
                            &format!("❌ Fix #F{fid} failed: <code>{}</code>", escape_html(&err.to_string())),
                            None,
                        )
                        .await;
                }
            }
        }
        ["fix", "dismiss", fid_s] => {
            if let Ok(fid) = fid_s.parse::<i64>() {
                let _ = runner.db.set_fix_proposal_status(fid, "dismissed").await;
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Dismissed"))
                    .await;
            }
        }
        ["fix", "rollback", sid_s] => {
            if let Ok(sid) = sid_s.parse::<i64>() {
                if let Ok(Some(s)) = runner.db.get_script(sid).await {
                    if s.version > 1 {
                        if let Ok(rolled) = runner
                            .db
                            .rollback_script_to_version(sid, s.version - 1)
                            .await
                        {
                            let _ = runner.approve_script(sid).await;
                            runner
                                .control_bot
                                .answer_callback(cb_id, Some("Rolled back!"))
                                .await;
                            let _ = runner
                                .control_bot
                                .send(
                                    ControlTopic::Alerts,
                                    None,
                                    &format!(
                                        "⏪ Rolled back <code>{}</code> to previous version (saved as v{}).",
                                        escape_html(&rolled.name),
                                        rolled.version
                                    ),
                                    None,
                                )
                                .await;
                        }
                    }
                }
            }
        }
        ["edit", action @ ("ok" | "okctx"), cid_s] => {
            let Ok(cid) = cid_s.parse::<i64>() else {
                return;
            };
            let Ok(Some(conf)) = runner.db.get_confirmation(cid).await else {
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Edit request not found"))
                    .await;
                return;
            };
            if conf.status != "pending" {
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Already processed"))
                    .await;
                return;
            }
            let _ = runner.db.resolve_confirmation(cid, "approved").await;
            let Ok(payload) = serde_json::from_str::<PendingScriptEditPayload>(&conf.payload_json)
            else {
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Invalid edit payload"))
                    .await;
                return;
            };
            let Ok(Some(script)) = runner.db.get_script(conf.script_id).await else {
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Script not found"))
                    .await;
                return;
            };
            let approved_samples = if *action == "okctx" {
                payload.samples.as_slice()
            } else {
                &[]
            };
            runner
                .control_bot
                .answer_callback(cb_id, Some("Revising with Tier 2 (Anthropic)..."))
                .await;
            let status_text = if approved_samples.is_empty() {
                format!(
                    "⏳ <b>Revising <code>{}</code> (v{}) with Tier 2 (Anthropic) without chat samples...</b>",
                    escape_html(&script.name),
                    script.version
                )
            } else {
                format!(
                    "⏳ <b>Revising <code>{}</code> (v{}) with Tier 2 (Anthropic) using {} approved sanitized sample(s)...</b>",
                    escape_html(&script.name),
                    script.version,
                    approved_samples.len()
                )
            };
            let progress_id = if let Some(mid) = msg_id.or(conf.control_msg_id.map(|m| m as i32)) {
                let _ = runner
                    .control_bot
                    .edit(
                        ControlTopic::Proposals,
                        mid,
                        Some(&payload.origin),
                        &status_text,
                        None,
                    )
                    .await;
                mid
            } else {
                match runner
                    .control_bot
                    .send(
                        ControlTopic::Proposals,
                        Some(&payload.origin),
                        &status_text,
                        None,
                    )
                    .await
                {
                    Ok(mid) => mid,
                    Err(_) => return,
                }
            };
            let _ = execute_script_edit_tier2(
                runner,
                &payload.origin,
                progress_id,
                &script,
                &payload.instruction,
                approved_samples,
            )
            .await;
        }
        ["edit", "cancel", cid_s] => {
            if let Ok(cid) = cid_s.parse::<i64>() {
                let _ = runner.db.resolve_confirmation(cid, "cancelled").await;
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Edit cancelled"))
                    .await;
                if let Some(mid) = msg_id {
                    let _ = runner
                        .control_bot
                        .edit(
                            ControlTopic::Proposals,
                            mid,
                            None,
                            "✖️ Script edit cancelled (zero messages sent to Anthropic).",
                            None,
                        )
                        .await;
                }
            }
        }
        ["del", "data", cid_s] => {
            if let Ok(cid) = cid_s.parse::<i64>() {
                if let Ok(Some(conf)) = runner.db.get_confirmation(cid).await {
                    if conf.status == "pending" {
                        let _ = runner.db.resolve_confirmation(cid, "approved").await;
                        let _ = SandboxDb::reset_script_db(
                            &runner.config.sandbox_db_dir,
                            conf.script_id,
                        );
                        let _ = runner.db.delete_script(conf.script_id).await;
                        runner
                            .control_bot
                            .answer_callback(cb_id, Some("Script & private data deleted"))
                            .await;
                        let _ = runner
                            .control_bot
                            .send(
                                ControlTopic::Proposals,
                                None,
                                &format!(
                                    "🗑️ Deleted script #{} and its private data store (<code>script_{}.db</code> + KV).",
                                    conf.script_id, conf.script_id
                                ),
                                None,
                            )
                            .await;
                    }
                }
            }
        }
        ["del", "keep", cid_s] => {
            if let Ok(cid) = cid_s.parse::<i64>() {
                let _ = runner.db.resolve_confirmation(cid, "cancelled").await;
                runner
                    .control_bot
                    .answer_callback(cb_id, Some("Kept disabled with data intact"))
                    .await;
            }
        }
        _ => {
            runner.control_bot.answer_callback(cb_id, None).await;
        }
    }
}

async fn proposal_origin(runner: &Arc<Runner>, pid: i64) -> Option<OriginRef> {
    runner
        .db
        .get_proposal(pid)
        .await
        .ok()
        .flatten()
        .map(|p| OriginRef {
            chat_id: p.chat_id,
            thread_id: p.thread_id,
            msg_id: p.origin_msg_id.map(|m| m as i32),
        })
}

// ── Shared Crash & Fix Card Formatters (used by Runner -> Control Bot Alerts) ──

pub fn format_concise_error_diagnosing_card(
    script: &ScriptRow,
    error_text: &str,
    logs_text: &str,
    paused_by_breaker: bool,
    consecutive: i64,
) -> String {
    let status_note = if paused_by_breaker {
        format!("⏸️ <b>Auto-paused</b> after {consecutive} error(s)")
    } else {
        format!("⚠️ Failure #{consecutive}")
    };
    let details = format!(
        "Error: {}\n{}",
        truncate_chars(error_text, 400),
        if logs_text.trim().is_empty() {
            String::new()
        } else {
            format!("Logs:\n{}", truncate_chars(logs_text, 400))
        }
    );
    format!(
        "🚨 <b>Script Error · <code>{}</code> (v{})</b>\n\
        {status_note}\n\
        ⏳ <i>Tier 2 (Anthropic) diagnosing &amp; drafting fix...</i>\n\
        <blockquote expandable>{}</blockquote>",
        escape_html(&script.name),
        script.version,
        escape_html(&details)
    )
}

pub fn format_concise_error_fix_card(
    script: &ScriptRow,
    error_text: &str,
    logs_text: &str,
    fix: Option<&FixProposalRow>,
    paused_by_breaker: bool,
    consecutive: i64,
) -> String {
    let status_note = if paused_by_breaker {
        format!("⏸️ <b>Auto-paused</b> after {consecutive} error(s)")
    } else {
        format!("⚠️ Failure #{consecutive}")
    };
    let mut lines = vec![
        format!(
            "🚨 <b>Script Error · <code>{}</code> (v{})</b>",
            escape_html(&script.name),
            script.version
        ),
        status_note,
        format!(
            "Error: <code>{}</code>",
            escape_html(&truncate_chars(error_text, 220))
        ),
    ];
    if let Some(fp) = fix {
        lines.push(format!(
            "\n🔧 <b>Proposed Fix #F{}:</b> {}",
            fp.id,
            escape_html(&truncate_chars(&fp.fix_summary, 280))
        ));
        lines.push(format!(
            "<blockquote expandable>Diagnosis:\n{}</blockquote>",
            escape_html(&truncate_chars(&fp.diagnosis_text, 600))
        ));
    } else if !logs_text.trim().is_empty() {
        lines.push(format!(
            "<blockquote expandable>{}</blockquote>",
            escape_html(&truncate_chars(logs_text, 500))
        ));
    }
    lines.join("\n")
}
