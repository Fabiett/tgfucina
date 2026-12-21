/// Default emoji used when a script calls `tg.react(msgId)` without specifying an emoji.
pub const DEFAULT_REACTION_EMOJI: &str = "🤖";

/// Brands every outgoing message from `tgfucina` in Rust so it is always visually
/// distinguishable from the owner's own human messages (and impossible for JS/LLM to omit).
pub fn brand_bot_message(
    script_label: Option<&str>,
    text: &str,
    parse_mode: Option<&str>,
) -> String {
    let trimmed = text.trim_start();
    if is_branded_bot_message(trimmed) {
        return text.to_string();
    }
    let is_plain = matches!(
        parse_mode.map(|s| s.to_lowercase()).as_deref(),
        Some("plain") | Some("text")
    );
    match (is_plain, script_label.map(str::trim).filter(|s| !s.is_empty())) {
        (true, Some(label)) => format!("⚒️ [tgfucina · {label}]\n{text}"),
        (true, None) => format!("⚒️ [tgfucina]\n{text}"),
        (false, Some(label)) => {
            format!("⚒️ <b>tgfucina</b> · <code>{}</code>\n{text}", escape_html(label))
        }
        (false, None) => format!("⚒️ <b>tgfucina</b>\n{text}"),
    }
}

/// Detects whether a Telegram message (raw HTML or entity-stripped plain text)
/// was sent by `tgfucina`, preventing command/script self-trigger loops.
pub fn is_branded_bot_message(text: &str) -> bool {
    let t = text.trim_start();
    t.starts_with("⚒️ tgfucina")
        || t.starts_with("⚒️ [tgfucina")
        || t.starts_with("⚒️ <b>tgfucina")
}

/// Escapes raw text for safe insertion into Telegram HTML messages.
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escapes an HTML attribute value (such as `href`).
pub fn escape_html_attr(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Truncates a string to at most `max_chars` characters, appending `…` if truncated.
pub fn truncate_chars(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        return input.to_string();
    }
    let mut out: String = input.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_html_and_truncates() {
        assert_eq!(escape_html("<b>a & b</b>"), "&lt;b&gt;a &amp; b&lt;/b&gt;");
        assert_eq!(truncate_chars("hello world", 5), "hell…");
        assert_eq!(truncate_chars("hi", 5), "hi");
    }
}
