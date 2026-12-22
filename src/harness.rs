use crate::db::{Db, ScriptRow};
use crate::format::{escape_html, truncate_chars};
use crate::llm::LlmClient;
use crate::sandbox::capabilities::parse_capabilities;
use crate::sandbox::{execute_script, validate_script, EntryPoint, ExecutionResult, RecordedAction, SandboxLimits};
use crate::tg::{HistoryQuery, MockTgGateway, ScriptScope, TgGateway, TgMessage, TgReactionCount};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessCheckResult {
    pub name: String,
    pub ok: bool,
    pub duration_ms: i64,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub logs: String,
    #[serde(default)]
    pub simulated_actions: Vec<RecordedAction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessReport {
    pub attempts: usize,
    pub repaired: bool,
    pub passed: bool,
    pub checks: Vec<HarnessCheckResult>,
}

impl HarnessReport {
    pub fn failure_feedback(&self) -> String {
        let mut out = String::new();
        for c in &self.checks {
            if !c.ok {
                out.push_str(&format!(
                    "- Check '{}' FAILED: {}\n",
                    c.name,
                    c.error.as_deref().unwrap_or(&c.summary)
                ));
                if !c.logs.trim().is_empty() {
                    out.push_str(&format!(
                        "  Logs:\n{}\n",
                        truncate_chars(&c.logs, 500)
                    ));
                }
            }
        }
        out
    }

    /// Compact summary line + expandable detailed breakdown for Telegram HTML.
    pub fn format_telegram_block(&self) -> String {
        let passed_count = self.checks.iter().filter(|c| c.ok).count();
        let total = self.checks.len();
        let icon = if self.passed { "✅" } else { "⚠️" };
        let repair_note = if self.repaired {
            format!(" (self-repaired in {} attempts)", self.attempts)
        } else {
            String::new()
        };

        let mut detail_lines = Vec::new();
        for c in &self.checks {
            let st = if c.ok { "✓" } else { "✗" };
            detail_lines.push(format!(
                "{st} <b>{}</b> ({}ms): {}",
                escape_html(&c.name),
                c.duration_ms,
                escape_html(&c.summary)
            ));
            if let Some(err) = &c.error {
                detail_lines.push(format!(
                    "   <code>{}</code>",
                    escape_html(&truncate_chars(err, 220))
                ));
            }
            for act in c.simulated_actions.iter().take(2) {
                if act.action == "send_message" {
                    if let Some(txt) = act.details.get("text").and_then(|v| v.as_str()) {
                        detail_lines.push(format!(
                            "   ↳ Preview: {}",
                            escape_html(&truncate_chars(txt, 180))
                        ));
                    }
                }
            }
        }

        format!(
            "{icon} <b>Self-Test Harness:</b> {passed_count}/{total} passed{repair_note}\n\
            <blockquote expandable>{}</blockquote>",
            detail_lines.join("\n")
        )
    }
}

pub fn entrypoints_for_trigger(trigger_kind: &str) -> Vec<EntryPoint> {
    match trigger_kind {
        "on_message" => vec![EntryPoint::OnMessage],
        "cron" => vec![EntryPoint::OnSchedule],
        "hybrid" => vec![EntryPoint::OnMessage, EntryPoint::OnSchedule],
        _ => vec![EntryPoint::Run],
    }
}

/// Runs the full automated self-test harness against a candidate script without extra real samples.
pub async fn run_self_test_harness(
    script: &ScriptRow,
    live_tg: Option<Arc<dyn TgGateway>>,
    db: &Db,
    llm: &LlmClient,
    base_limits: &SandboxLimits,
) -> HarnessReport {
    run_self_test_harness_with_fixtures(script, live_tg, db, llm, base_limits, &[]).await
}

/// Runs the full automated self-test harness against a candidate script:
/// 1. Static validation (capabilities + QuickJS syntax + entrypoints)
/// 2. Synthetic empty-chat edge case (in isolated `:memory:` sandbox DB)
/// 3. Synthetic realistic fixture messages + Telegram HTML validation
/// 4. Optional real user-approved group messages replay (when confirmed via `.allowctx`/`.ok ctx`)
/// 5. Optional live read-only dry-run against the real target chat/topic (when authorized)
pub async fn run_self_test_harness_with_fixtures(
    script: &ScriptRow,
    live_tg: Option<Arc<dyn TgGateway>>,
    db: &Db,
    llm: &LlmClient,
    base_limits: &SandboxLimits,
    approved_samples: &[TgMessage],
) -> HarnessReport {
    let mut checks = Vec::new();

    // 1. Static validation
    let t0 = Instant::now();
    let static_res = async {
        parse_capabilities(&script.capabilities())?;
        validate_script(&script.code, &script.trigger_kind).await?;
        Ok::<(), anyhow::Error>(())
    }
    .await;
    match static_res {
        Ok(()) => checks.push(HarnessCheckResult {
            name: "static_validation".into(),
            ok: true,
            duration_ms: t0.elapsed().as_millis() as i64,
            summary: "Capabilities, JS syntax & entrypoints valid".into(),
            error: None,
            logs: String::new(),
            simulated_actions: Vec::new(),
        }),
        Err(err) => {
            checks.push(HarnessCheckResult {
                name: "static_validation".into(),
                ok: false,
                duration_ms: t0.elapsed().as_millis() as i64,
                summary: "Static validation failed".into(),
                error: Some(err.to_string()),
                logs: String::new(),
                simulated_actions: Vec::new(),
            });
            return HarnessReport {
                attempts: 1,
                repaired: false,
                passed: false,
                checks,
            };
        }
    }

    let test_limits = SandboxLimits {
        memory_limit_bytes: base_limits.memory_limit_bytes,
        timeout: base_limits.timeout.min(Duration::from_secs(5)),
        max_writes: base_limits.max_writes,
        daily_llm_call_limit: base_limits.daily_llm_call_limit,
        sandbox_db_dir: base_limits.sandbox_db_dir.clone(),
        sandbox_db_max_mb: base_limits.sandbox_db_max_mb,
    };

    // Use a synthetic script_id = 0 for isolated :memory: sandbox DB during synthetic cases
    let mut synthetic_script = script.clone();
    synthetic_script.id = 0;

    let entrypoints = entrypoints_for_trigger(&script.trigger_kind);

    // 2. Synthetic empty-chat test
    {
        let mock_empty = Arc::new(MockTgGateway::new());
        let empty_msg = TgMessage {
            id: 1,
            chat_id: script.chat_id,
            thread_id: script.thread_id.unwrap_or(0),
            sender_id: Some(100),
            sender_name: "TestUser".into(),
            sender_username: Some("testuser".into()),
            sender_is_bot: false,
            text: String::new(),
            date_unix: chrono::Utc::now().timestamp(),
            outgoing: false,
            is_forwarded: false,
            reply_to_msg_id: None,
            reactions: Vec::new(),
        };

        for entry in &entrypoints {
            let incoming = if *entry == EntryPoint::OnMessage {
                Some(empty_msg.clone())
            } else {
                None
            };
            let res = execute_script(
                &synthetic_script,
                *entry,
                incoming,
                true,
                test_limits.clone(),
                db.clone(),
                mock_empty.clone(),
                llm.clone(),
            )
            .await;
            checks.push(eval_exec_check(
                &format!("synthetic_empty:{}", entry.js_name()),
                res,
            ));
        }
    }

    // 3. Synthetic realistic fixtures test (HTML chars, reactions, replies, bots, outgoing bot msg)
    {
        let mock_fx = Arc::new(MockTgGateway::new());
        let now = chrono::Utc::now().timestamp();
        let thread = script.thread_id.unwrap_or(0);
        let sample_trigger_text = build_sample_matching_text(script.match_regex.as_deref());

        let fx_messages = vec![
            TgMessage {
                id: 101,
                chat_id: script.chat_id,
                thread_id: thread,
                sender_id: Some(1001),
                sender_name: "Alice <Dev> & Co".into(),
                sender_username: Some("alice".into()),
                sender_is_bot: false,
                text: sample_trigger_text.clone(),
                date_unix: now - 3600,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: vec![
                    TgReactionCount {
                        emoji: "🔥".into(),
                        count: 3,
                    },
                    TgReactionCount {
                        emoji: "👍".into(),
                        count: 1,
                    },
                ],
            },
            TgMessage {
                id: 102,
                chat_id: script.chat_id,
                thread_id: thread,
                sender_id: Some(1002),
                sender_name: "Bob".into(),
                sender_username: Some("bob".into()),
                sender_is_bot: false,
                text: "Replying to Alice with <b>raw</b> & symbols".into(),
                date_unix: now - 1800,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: Some(101),
                reactions: Vec::new(),
            },
            TgMessage {
                id: 103,
                chat_id: script.chat_id,
                thread_id: thread,
                sender_id: Some(9999),
                sender_name: "HelperBot".into(),
                sender_username: Some("helper_bot".into()),
                sender_is_bot: true,
                text: "Automated alert".into(),
                date_unix: now - 900,
                outgoing: false,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: Vec::new(),
            },
            TgMessage {
                id: 104,
                chat_id: script.chat_id,
                thread_id: thread,
                sender_id: Some(42),
                sender_name: "Owner".into(),
                sender_username: Some("owner".into()),
                sender_is_bot: false,
                text: "⚒️ tgfucina · previous\nPrevious bot post".into(),
                date_unix: now - 300,
                outgoing: true,
                is_forwarded: false,
                reply_to_msg_id: None,
                reactions: Vec::new(),
            },
        ];

        {
            let mut st = mock_fx.state.lock().await;
            st.messages = fx_messages.clone();
        }

        let trigger_msg = fx_messages[0].clone();
        for entry in &entrypoints {
            let incoming = if *entry == EntryPoint::OnMessage {
                Some(trigger_msg.clone())
            } else {
                None
            };
            let res = execute_script(
                &synthetic_script,
                *entry,
                incoming,
                true,
                test_limits.clone(),
                db.clone(),
                mock_fx.clone(),
                llm.clone(),
            )
            .await;
            checks.push(eval_exec_check(
                &format!("synthetic_fixtures:{}", entry.js_name()),
                res,
            ));
        }
    }

    // 3b. Replay user-approved real group sample messages (when explicitly confirmed by user)
    if !approved_samples.is_empty() {
        let mock_real = Arc::new(MockTgGateway::new());
        {
            let mut st = mock_real.state.lock().await;
            st.messages = approved_samples.to_vec();
        }
        for entry in &entrypoints {
            if *entry == EntryPoint::OnMessage {
                let t_real = Instant::now();
                let mut first_err: Option<String> = None;
                let mut combined_logs = String::new();
                let mut all_actions = Vec::new();
                let mut replayed = 0usize;
                for sample in approved_samples.iter().take(5) {
                    replayed += 1;
                    let res = execute_script(
                        &synthetic_script,
                        EntryPoint::OnMessage,
                        Some(sample.clone()),
                        true,
                        test_limits.clone(),
                        db.clone(),
                        mock_real.clone(),
                        llm.clone(),
                    )
                    .await;
                    let eval = eval_exec_check("real_sample", res);
                    if !eval.logs.is_empty() {
                        combined_logs.push_str(&format!("[msg #{}]\n{}\n", sample.id, eval.logs));
                    }
                    all_actions.extend(eval.simulated_actions);
                    if !eval.ok {
                        first_err = Some(format!(
                            "Failed on real sample msg #{} ('{}'): {}",
                            sample.id,
                            truncate_chars(&sample.text, 80),
                            eval.error.unwrap_or(eval.summary)
                        ));
                        break;
                    }
                }
                checks.push(HarnessCheckResult {
                    name: "real_samples:onMessage".into(),
                    ok: first_err.is_none(),
                    duration_ms: t_real.elapsed().as_millis() as i64,
                    summary: if first_err.is_none() {
                        format!(
                            "OK ({replayed} approved real msg(s), {} simulated action(s))",
                            all_actions.len()
                        )
                    } else {
                        format!("Failed during real sample replay ({replayed} tested)")
                    },
                    error: first_err,
                    logs: truncate_chars(&combined_logs, 1200),
                    simulated_actions: all_actions,
                });
            } else {
                let res = execute_script(
                    &synthetic_script,
                    *entry,
                    None,
                    true,
                    test_limits.clone(),
                    db.clone(),
                    mock_real.clone(),
                    llm.clone(),
                )
                .await;
                checks.push(eval_exec_check(
                    &format!("real_samples:{}", entry.js_name()),
                    res,
                ));
            }
        }
    }

    // 4. Live read-only dry-run against actual target chat/topic (if Telegram is authorized)
    if let Some(tg) = live_tg {
        if tg.is_authorized().await.unwrap_or(false) {
            let scope = ScriptScope {
                chat_id: script.chat_id,
                thread_id: script.thread_id,
            };
            let real_sample_msg = if entrypoints.contains(&EntryPoint::OnMessage) {
                tg.get_messages(
                    &scope,
                    HistoryQuery {
                        limit: 10,
                        ..Default::default()
                    },
                )
                .await
                .ok()
                .and_then(|msgs| {
                    msgs.into_iter().find(|m| {
                        !m.is_forwarded
                            && !m.sender_is_bot
                            && !crate::format::is_branded_bot_message(&m.text)
                    })
                })
            } else {
                None
            };

            for entry in &entrypoints {
                let incoming = if *entry == EntryPoint::OnMessage {
                    Some(real_sample_msg.clone().unwrap_or_else(|| TgMessage {
                        id: 1,
                        chat_id: script.chat_id,
                        thread_id: script.thread_id.unwrap_or(0),
                        sender_id: Some(1001),
                        sender_name: "SampleUser".into(),
                        sender_username: Some("sample".into()),
                        sender_is_bot: false,
                        text: build_sample_matching_text(script.match_regex.as_deref()),
                        date_unix: chrono::Utc::now().timestamp(),
                        outgoing: false,
                        is_forwarded: false,
                        reply_to_msg_id: None,
                        reactions: Vec::new(),
                    }))
                } else {
                    None
                };

                let res = execute_script(
                    script,
                    *entry,
                    incoming,
                    true,
                    test_limits.clone(),
                    db.clone(),
                    tg.clone(),
                    llm.clone(),
                )
                .await;
                checks.push(eval_exec_check(
                    &format!("live_dry_run:{}", entry.js_name()),
                    res,
                ));
            }
        }
    }

    let passed = checks.iter().all(|c| c.ok);
    HarnessReport {
        attempts: 1,
        repaired: false,
        passed,
        checks,
    }
}

fn eval_exec_check(name: &str, res: ExecutionResult) -> HarnessCheckResult {
    if !res.ok {
        return HarnessCheckResult {
            name: name.to_string(),
            ok: false,
            duration_ms: res.duration_ms,
            summary: "Runtime error".into(),
            error: res.error.or_else(|| Some("Execution failed".into())),
            logs: res.logs,
            simulated_actions: res.actions,
        };
    }

    // Validate Telegram HTML balance on any simulated sendMessage / editMessage
    for act in &res.actions {
        if matches!(act.action.as_str(), "send_message" | "edit_message") {
            let parse_mode = act
                .details
                .get("parse_mode")
                .and_then(|v| v.as_str())
                .unwrap_or("html");
            if !matches!(parse_mode, "plain" | "text") {
                if let Some(txt) = act.details.get("text").and_then(|v| v.as_str()) {
                    if let Err(html_err) = validate_telegram_html(txt) {
                        return HarnessCheckResult {
                            name: name.to_string(),
                            ok: false,
                            duration_ms: res.duration_ms,
                            summary: "Malformed Telegram HTML in outgoing message".into(),
                            error: Some(html_err),
                            logs: res.logs,
                            simulated_actions: res.actions,
                        };
                    }
                }
            }
        }
    }

    let action_summary = if res.actions.is_empty() {
        "OK (no writes)".to_string()
    } else {
        format!("OK ({} simulated action(s))", res.actions.len())
    };

    HarnessCheckResult {
        name: name.to_string(),
        ok: true,
        duration_ms: res.duration_ms,
        summary: action_summary,
        error: None,
        logs: res.logs,
        simulated_actions: res.actions,
    }
}

fn build_sample_matching_text(match_regex: Option<&str>) -> String {
    let Some(re_str) = match_regex.map(str::trim).filter(|s| !s.is_empty()) else {
        return "Hello team! Checking status & scores <today>".to_string();
    };
    // Simple best-effort sample for common command-style regexes like `^!score` or `/poll`
    let cleaned = re_str
        .trim_start_matches('^')
        .trim_end_matches('$')
        .replace("\\b", "")
        .replace("\\s+", " ")
        .replace("\\d+", "42")
        .replace("\\w+", "test")
        .replace(".*", " sample");
    let first_alt = cleaned.split('|').next().unwrap_or(&cleaned).trim();
    if !first_alt.is_empty() && first_alt.len() <= 64 {
        first_alt.to_string()
    } else {
        "Hello team! Sample trigger message".to_string()
    }
}

/// Lightweight tag-balance verifier for Telegram HTML subset (`b`, `i`, `u`, `s`, `code`, `pre`, `a`, `blockquote`, `tg-spoiler`).
pub fn validate_telegram_html(input: &str) -> Result<(), String> {
    let allowed = [
        "b",
        "strong",
        "i",
        "em",
        "u",
        "ins",
        "s",
        "strike",
        "del",
        "code",
        "pre",
        "a",
        "blockquote",
        "tg-spoiler",
    ];
    let mut stack: Vec<String> = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(end_rel) = input[i + 1..].find('>') else {
                return Err(
                    "Unescaped '<' without matching '>' in HTML message (use escapeHtml() for user text)".into(),
                );
            };
            let tag_inner = input[i + 1..i + 1 + end_rel].trim();
            i = i + 1 + end_rel + 1;
            if tag_inner.is_empty() {
                return Err("Empty '<>' tag in HTML message".into());
            }
            let is_closing = tag_inner.starts_with('/');
            let name_raw = if is_closing {
                tag_inner[1..].trim()
            } else {
                tag_inner
                    .split(|c: char| c.is_whitespace() || c == '/')
                    .next()
                    .unwrap_or("")
            };
            let name = name_raw.to_lowercase();
            if !allowed.contains(&name.as_str()) {
                return Err(format!(
                    "Unsupported/unescaped HTML tag '<{tag_inner}>' (escape user text with escapeHtml())"
                ));
            }
            if is_closing {
                match stack.pop() {
                    Some(open) if open == name => {}
                    Some(open) => {
                        return Err(format!(
                            "Mismatched HTML closing tag '</{name}>', expected '</{open}>'"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "Unexpected HTML closing tag '</{name}>' with no matching opening tag"
                        ));
                    }
                }
            } else if !tag_inner.ends_with('/') {
                stack.push(name);
            }
        } else {
            i += 1;
        }
    }

    if let Some(unclosed) = stack.pop() {
        return Err(format!("Unclosed HTML tag '<{unclosed}>'"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_telegram_html_tags() {
        assert!(validate_telegram_html("<b>Hello</b> <code>Alice &amp; Bob</code>").is_ok());
        assert!(validate_telegram_html("<blockquote expandable>details</blockquote>").is_ok());
        assert!(validate_telegram_html("<b>unclosed").is_err());
        assert!(validate_telegram_html("Alice <Dev>").is_err());
    }
}
