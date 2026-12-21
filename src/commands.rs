use crate::db::ScriptRow;
use crate::format::{escape_html, truncate_chars};
use crate::generator::{generate_new_script, revise_existing_script};
use crate::runner::Runner;
use crate::sandbox::capabilities::{capability_warnings, parse_capabilities};
use crate::sandbox::{EntryPoint, ExecutionResult};
use crate::tg::TgMessage;
use anyhow::{bail, Result};
use std::sync::Arc;

const VERSION: &str = env!("CARGO_PKG_VERSION");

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
        "🟢 <b>tgfucina v{VERSION} online</b>\n\
        • Scripts: <b>{active}</b> active, <b>{drafts}</b> draft\n\
        • LLM: <code>{}/{}</code>{}\n\
        Send <code>.help</code> in Saved Messages to control scripts.",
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
        "🔴 <b>tgfucina v{VERSION} going offline</b>\n\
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

/// Parses and executes a Saved Messages dot-command (e.g. `.new`, `.dryrun`, `.approve`).
pub async fn handle_command(runner: &Arc<Runner>, msg: &TgMessage) -> Result<()> {
    let raw = msg.text.trim();
    let mut parts = raw.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("").to_lowercase();
    let args = parts.next().unwrap_or("").trim();

    let reply = match cmd.as_str() {
        ".help" | ".start" => render_help(runner),
        ".status" => render_status(runner).await?,
        ".chats" => handle_chats(runner, args).await?,
        ".topics" => handle_topics(runner, args).await?,
        ".new" => handle_new(runner, args).await?,
        ".revise" => handle_revise(runner, args).await?,
        ".scripts" | ".list" => render_scripts(runner).await?,
        ".show" => handle_show(runner, args).await?,
        ".dryrun" => handle_run_cmd(runner, args, true).await?,
        ".run" => handle_run_cmd(runner, args, false).await?,
        ".approve" => handle_approve(runner, args).await?,
        ".pause" => handle_set_status(runner, args, "paused").await?,
        ".resume" => handle_approve(runner, args).await?,
        ".delete" => handle_delete(runner, args).await?,
        ".logs" => handle_logs(runner, args).await?,
        ".errors" => handle_errors(runner).await?,
        ".restart" => {
            runner.request_shutdown("Saved Messages .restart command");
            "🔄 <b>Restarting tgfucina...</b>".to_string()
        }
        _ => return Ok(()),
    };

    runner.tg.send_saved_message(&reply).await?;
    Ok(())
}

fn render_help(runner: &Arc<Runner>) -> String {
    let url = runner
        .config
        .dashboard_public_url
        .as_deref()
        .map(|u| format!("\n🌐 Web UI: {}", escape_html(u)))
        .unwrap_or_default();

    format!(
        "<b>tgfucina v{VERSION} — Saved Messages Commands</b>\n\
        • <code>.chats [filter]</code> — List dialogs &amp; chat IDs\n\
        • <code>.topics &lt;chat_id&gt;</code> — List forum topics &amp; thread IDs\n\
        • <code>.new &lt;chat_id&gt;[:thread_id] &lt;prompt&gt;</code> — Generate draft script via LLM\n\
        • <code>.revise &lt;id&gt; &lt;instruction&gt;</code> — Revise script (returns to draft)\n\
        • <code>.show &lt;id&gt;</code> — Preview script code &amp; capabilities\n\
        • <code>.dryrun &lt;id&gt;</code> — Run safely with simulated writes\n\
        • <code>.approve &lt;id&gt;</code> — Approve &amp; activate script\n\
        • <code>.run &lt;id&gt;</code> — Execute an approved script now\n\
        • <code>.pause &lt;id&gt;</code> / <code>.resume &lt;id&gt;</code> / <code>.delete &lt;id&gt;</code>\n\
        • <code>.scripts</code> — List all scripts\n\
        • <code>.logs &lt;id&gt;</code> — Recent runs &amp; LLM usage for a script\n\
        • <code>.status</code> / <code>.errors</code> / <code>.restart</code>{url}"
    )
}

async fn render_status(runner: &Arc<Runner>) -> Result<String> {
    let scripts = runner.db.list_scripts().await?;
    let active = scripts.iter().filter(|s| s.status == "active").count();
    let drafts = scripts.iter().filter(|s| s.status == "draft").count();
    let errored = scripts.iter().filter(|s| s.status == "errored").count();
    let llm_stats = runner.db.llm_usage_summary().await?;
    let uptime = runner.started_at.elapsed().as_secs();

    Ok(format!(
        "<b>tgfucina Status</b>\n\
        • Uptime: <b>{uptime}s</b>\n\
        • Scripts: <b>{active}</b> active · <b>{drafts}</b> draft · <b>{errored}</b> errored (total {})\n\
        • LLM: <code>{}/{}</code>\n\
        • LLM 24h: <b>{}</b> reqs / <b>{}</b> tokens (in-script: <b>{}</b> calls / <b>{}</b> tokens)\n\
        • Limits: {}MB RAM · {}s hook / {}s job timeout · max {} writes/run",
        scripts.len(),
        escape_html(runner.llm.provider_name()),
        escape_html(runner.llm.model_name()),
        llm_stats.requests_24h,
        llm_stats.total_tokens_24h,
        llm_stats.script_llm_calls_24h,
        llm_stats.script_llm_tokens_24h,
        runner.config.script_memory_limit_mb,
        runner.config.script_hook_timeout_secs,
        runner.config.script_job_timeout_secs,
        runner.config.script_max_writes_per_run,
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

async fn handle_topics(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let chat_id: i64 = args
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("Usage: .topics <chat_id>"))?;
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

async fn handle_new(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let mut parts = args.splitn(2, char::is_whitespace);
    let target = parts.next().unwrap_or("").trim();
    let prompt = parts.next().unwrap_or("").trim();
    if target.is_empty() || prompt.is_empty() {
        bail!("Usage: .new <chat_id>[:thread_id] <instruction>");
    }

    let (chat_id, thread_id) = parse_scope_arg(target)?;
    let generated = generate_new_script(
        &runner.db,
        &runner.llm,
        chat_id,
        thread_id,
        prompt,
        runner.config.script_max_writes_per_run,
    )
    .await?;

    Ok(format_script_preview(
        &generated.script,
        &generated.warnings,
        generated.repaired,
        true,
    ))
}

async fn handle_revise(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let mut parts = args.splitn(2, char::is_whitespace);
    let id_str = parts.next().unwrap_or("").trim();
    let instruction = parts.next().unwrap_or("").trim();
    let id: i64 = id_str
        .parse()
        .map_err(|_| anyhow::anyhow!("Usage: .revise <script_id> <instruction>"))?;
    if instruction.is_empty() {
        bail!("Usage: .revise <script_id> <instruction>");
    }

    let generated = revise_existing_script(&runner.db, &runner.llm, id, instruction).await?;
    Ok(format_script_preview(
        &generated.script,
        &generated.warnings,
        generated.repaired,
        true,
    ))
}

async fn render_scripts(runner: &Arc<Runner>) -> Result<String> {
    let scripts = runner.db.list_scripts().await?;
    if scripts.is_empty() {
        return Ok("<i>No scripts created yet. Use</i> <code>.new &lt;chat_id&gt;[:thread_id] &lt;prompt&gt;</code>".into());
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
        let llm_badge = if s.has_capability("llm_call") {
            " [🤖 LLM]"
        } else {
            ""
        };
        lines.push(format!(
            "{icon} <b>#{} {}</b> (v{}, <code>{}</code>, {}, scope <code>{}</code>){}\n   {}",
            s.id,
            escape_html(&s.name),
            s.version,
            escape_html(&s.status),
            escape_html(&s.trigger_kind),
            scope,
            llm_badge,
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
    Ok(format_script_preview(&script, &warnings, false, true))
}

async fn handle_approve(runner: &Arc<Runner>, args: &str) -> Result<String> {
    let id = parse_id_arg(args, ".approve <script_id>")?;
    let script = runner.approve_script(id).await?;
    let llm_note = if script.has_capability("llm_call") {
        "\n⚠️ <b>Explicit AI cost enabled:</b> this script is permitted to call <code>llm.complete()</code> (logged &amp; daily-capped)."
    } else {
        ""
    };
    Ok(format!(
        "✅ <b>Approved &amp; activated script #{} ({})</b>\n\
        • Trigger: <code>{}</code>{}\n\
        • Run now anytime with <code>.run {}</code> (or <code>.dryrun {}</code>).{}",
        script.id,
        escape_html(&script.name),
        escape_html(&script.trigger_kind),
        script
            .next_run_at
            .as_deref()
            .map(|n| format!(" · next run: <code>{}</code>", escape_html(n)))
            .unwrap_or_default(),
        script.id,
        script.id,
        llm_note
    ))
}

async fn handle_run_cmd(runner: &Arc<Runner>, args: &str, dry_run: bool) -> Result<String> {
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
        _ => EntryPoint::Run,
    };

    let res = runner
        .execute_and_record(
            &script,
            entry,
            if dry_run { "dry_run" } else { "manual" },
            None,
            dry_run,
        )
        .await?;

    Ok(format_run_summary(&script, &res))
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
        Ok(format!("🗑️ Deleted script <b>#{id}</b> and its KV/history."))
    } else {
        bail!("Script #{id} not found");
    }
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
        let mode = if r.dry_run != 0 { " [DRY-RUN]" } else { "" };
        let llm_info = if r.llm_calls > 0 {
            format!(" · 🤖 {} LLM call(s) ({} tok)", r.llm_calls, r.llm_tokens)
        } else {
            String::new()
        };
        lines.push(format!(
            "{icon} <b>Run #{}</b> ({}{mode}) · {}ms{llm_info}\n   {}{}",
            r.id,
            escape_html(&r.trigger_source),
            r.duration_ms,
            escape_html(&r.created_at),
            r.error_message
                .as_deref()
                .map(|e| format!("\n   Error: <code>{}</code>", escape_html(&truncate_chars(e, 200))))
                .unwrap_or_default()
        ));
    }
    Ok(lines.join("\n"))
}

async fn handle_errors(runner: &Arc<Runner>) -> Result<String> {
    let errs = runner.db.list_error_logs(10).await?;
    if errs.is_empty() {
        return Ok("✅ <i>No recorded error logs.</i>".into());
    }
    let mut lines = vec!["<b>Recent Error Logs</b>".to_string()];
    for e in errs {
        lines.push(format!(
            "• <b>#{}</b> [<code>{}</code>] {} — <code>{}</code>",
            e.id,
            escape_html(&e.source),
            escape_html(&e.created_at),
            escape_html(&truncate_chars(&e.message, 180))
        ));
    }
    Ok(lines.join("\n"))
}

fn format_script_preview(
    script: &ScriptRow,
    warnings: &[String],
    repaired: bool,
    include_code: bool,
) -> String {
    let scope = match script.thread_id {
        Some(tid) => format!("{}:{tid}", script.chat_id),
        None => format!("{} (all topics)", script.chat_id),
    };
    let caps = script.capabilities().join(", ");
    let mut out = format!(
        "📝 <b>Script #{} — {}</b> (v{}, <code>{}</code>){}\n\
        {}\n\
        • Scope: <code>{}</code>\n\
        • Trigger: <code>{}</code>{}{}\n\
        • Capabilities: <code>{}</code>",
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
            .map(|c| format!(" · cron <code>{}</code>", escape_html(c)))
            .unwrap_or_default(),
        script
            .match_regex
            .as_deref()
            .map(|r| format!(" · regex <code>{}</code>", escape_html(r)))
            .unwrap_or_default(),
        if caps.is_empty() { "none".to_string() } else { escape_html(&caps) },
    );

    for w in warnings {
        out.push_str(&format!("\n⚠️ <b>{}</b>", escape_html(w)));
    }

    if include_code {
        let snippet = truncate_chars(&script.code, 1800);
        out.push_str(&format!(
            "\n\n<pre><code class=\"language-javascript\">{}</code></pre>",
            escape_html(&snippet)
        ));
    }

    if script.status == "draft" {
        out.push_str(&format!(
            "\n\nNext: <code>.dryrun {}</code> to test safely, or <code>.approve {}</code> to enable.",
            script.id, script.id
        ));
    }
    out
}

fn format_run_summary(script: &ScriptRow, res: &ExecutionResult) -> String {
    let mode = if res.dry_run { "DRY-RUN" } else { "LIVE RUN" };
    let icon = if res.ok { "✅" } else { "❌" };
    let mut out = format!(
        "{icon} <b>[{mode}] Script #{} ({})</b> — {}ms",
        script.id,
        escape_html(&script.name),
        res.duration_ms
    );

    if res.llm_calls > 0 {
        out.push_str(&format!(
            "\n🤖 <b>Explicit LLM usage:</b> {} call(s), {} total tokens",
            res.llm_calls, res.llm_tokens
        ));
    }

    if !res.actions.is_empty() {
        out.push_str("\n\n<b>Actions:</b>");
        for a in res.actions.iter().take(10) {
            let tag = if a.simulated { "[sim]" } else { "[real]" };
            out.push_str(&format!(
                "\n• {tag} <code>{}</code> — {}",
                escape_html(&a.action),
                escape_html(&truncate_chars(&a.summary, 160))
            ));
        }
    }

    if !res.logs.trim().is_empty() {
        out.push_str(&format!(
            "\n\n<b>Logs:</b>\n<pre>{}</pre>",
            escape_html(&truncate_chars(res.logs.trim(), 900))
        ));
    }

    if let Some(ref err) = res.error {
        out.push_str(&format!(
            "\n\n<b>Error:</b> <code>{}</code>",
            escape_html(&truncate_chars(err, 400))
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
        .parse::<i64>()
        .map_err(|_| anyhow::anyhow!("Usage: {usage}"))
}
