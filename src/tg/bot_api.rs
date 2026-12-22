use crate::format::truncate_chars;
use anyhow::{anyhow, bail, Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr};
use std::time::Duration;

const TELEGRAM_BOT_API_BASE: &str = "https://api.telegram.org";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InlineButton {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callback_data: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

impl InlineButton {
    pub fn callback(text: impl Into<String>, data: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            callback_data: Some(data.into()),
            url: None,
        }
    }

    pub fn link(text: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            callback_data: None,
            url: Some(url.into()),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InlineKeyboard {
    pub inline_keyboard: Vec<Vec<InlineButton>>,
}

impl InlineKeyboard {
    pub fn new(rows: Vec<Vec<InlineButton>>) -> Self {
        Self {
            inline_keyboard: rows,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.inline_keyboard.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotMe {
    pub id: i64,
    pub is_bot: bool,
    pub first_name: String,
    pub username: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BotUser {
    pub id: i64,
    #[serde(default)]
    pub is_bot: bool,
    #[serde(default)]
    pub first_name: String,
    pub last_name: Option<String>,
    pub username: Option<String>,
}

impl BotUser {
    pub fn display_name(&self) -> String {
        match &self.last_name {
            Some(last) if !last.trim().is_empty() => format!("{} {}", self.first_name, last),
            _ if !self.first_name.trim().is_empty() => self.first_name.clone(),
            _ => self
                .username
                .as_ref()
                .map(|u| format!("@{u}"))
                .unwrap_or_else(|| format!("User {}", self.id)),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct BotChat {
    pub id: i64,
    #[serde(rename = "type")]
    pub chat_type: String,
    pub title: Option<String>,
    pub username: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BotMessage {
    pub message_id: i32,
    pub message_thread_id: Option<i64>,
    pub from: Option<BotUser>,
    pub chat: BotChat,
    #[serde(default)]
    pub date: i64,
    pub text: Option<String>,
    pub caption: Option<String>,
    pub forward_origin: Option<serde_json::Value>,
    pub forward_date: Option<i64>,
    pub reply_to_message: Option<Box<BotMessage>>,
}

impl BotMessage {
    pub fn effective_text(&self) -> String {
        self.text
            .clone()
            .or_else(|| self.caption.clone())
            .unwrap_or_default()
    }

    pub fn is_forwarded(&self) -> bool {
        self.forward_origin.is_some() || self.forward_date.is_some()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct BotCallbackQuery {
    pub id: String,
    pub from: BotUser,
    pub message: Option<BotMessage>,
    pub data: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BotUpdate {
    pub update_id: i64,
    pub message: Option<BotMessage>,
    pub callback_query: Option<BotCallbackQuery>,
}

#[derive(Debug, Deserialize)]
struct ApiResponse<T> {
    ok: bool,
    result: Option<T>,
    description: Option<String>,
    error_code: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct ForumTopicResult {
    message_thread_id: i64,
}

#[derive(Clone)]
pub struct BotApiClient {
    http: Client,
    token: String,
    base_url: String,
}

impl BotApiClient {
    pub fn new(token: impl Into<String>, force_ipv4: bool) -> Result<Self> {
        Self::with_base_url(token, TELEGRAM_BOT_API_BASE, force_ipv4)
    }

    pub fn with_base_url(
        token: impl Into<String>,
        base_url: impl Into<String>,
        force_ipv4: bool,
    ) -> Result<Self> {
        let mut builder = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(45));
        if force_ipv4 {
            builder = builder.local_address(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        }
        let http = builder.build().context("Failed to build Bot API HTTP client")?;
        Ok(Self {
            http,
            token: token.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
        })
    }

    fn endpoint(&self, method: &str) -> String {
        format!("{}/bot{}/{}", self.base_url, self.token, method)
    }

    async fn call<T: serde::de::DeserializeOwned>(
        &self,
        method: &str,
        body: &serde_json::Value,
    ) -> Result<T> {
        let resp = self
            .http
            .post(self.endpoint(method))
            .json(body)
            .send()
            .await
            .with_context(|| format!("Bot API network error calling {method}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let parsed: ApiResponse<T> = serde_json::from_str(&text).with_context(|| {
            format!(
                "Bot API invalid JSON on {method} (HTTP {status}): {}",
                truncate_chars(&text, 240)
            )
        })?;
        if !parsed.ok {
            let desc = parsed
                .description
                .unwrap_or_else(|| format!("HTTP {status}"));
            let code = parsed.error_code.unwrap_or(status.as_u16() as i64);
            bail!("Telegram Bot API error {code} on {method}: {desc}");
        }
        parsed
            .result
            .ok_or_else(|| anyhow!("Telegram Bot API {method} returned ok=true with null result"))
    }

    pub async fn get_me(&self) -> Result<BotMe> {
        self.call("getMe", &serde_json::json!({})).await
    }

    pub async fn get_updates(&self, offset: i64, timeout_secs: u64) -> Result<Vec<BotUpdate>> {
        let body = serde_json::json!({
            "offset": offset,
            "timeout": timeout_secs,
            "allowed_updates": ["message", "callback_query"],
        });
        self.call("getUpdates", &body).await
    }

    pub async fn create_forum_topic(
        &self,
        chat_id: i64,
        name: &str,
        icon_color: Option<i64>,
    ) -> Result<i64> {
        let mut body = serde_json::json!({
            "chat_id": chat_id,
            "name": truncate_chars(name, 120),
        });
        if let Some(color) = icon_color {
            body["icon_color"] = serde_json::json!(color);
        }
        let res: ForumTopicResult = self.call("createForumTopic", &body).await?;
        Ok(res.message_thread_id)
    }

    pub async fn send_message(
        &self,
        chat_id: i64,
        thread_id: Option<i64>,
        html: &str,
        reply_to: Option<i32>,
        reply_markup: Option<&InlineKeyboard>,
        silent: bool,
    ) -> Result<i32> {
        let clamped = clamp_bot_api_html(html);
        let mut body = serde_json::json!({
            "chat_id": chat_id,
            "text": clamped,
            "parse_mode": "HTML",
            "disable_notification": silent,
            "link_preview_options": { "is_disabled": true },
        });
        if let Some(tid) = thread_id.filter(|&t| t > 0) {
            body["message_thread_id"] = serde_json::json!(tid);
        }
        if let Some(rid) = reply_to.filter(|&r| r > 0) {
            body["reply_parameters"] = serde_json::json!({
                "message_id": rid,
                "allow_sending_without_reply": true,
            });
        }
        if let Some(kb) = reply_markup.filter(|k| !k.is_empty()) {
            body["reply_markup"] = serde_json::to_value(kb)?;
        }
        let msg: BotMessage = self.call("sendMessage", &body).await?;
        Ok(msg.message_id)
    }

    pub async fn edit_message_text(
        &self,
        chat_id: i64,
        message_id: i32,
        html: &str,
        reply_markup: Option<&InlineKeyboard>,
    ) -> Result<()> {
        let clamped = clamp_bot_api_html(html);
        let mut body = serde_json::json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "text": clamped,
            "parse_mode": "HTML",
            "link_preview_options": { "is_disabled": true },
        });
        if let Some(kb) = reply_markup.filter(|k| !k.is_empty()) {
            body["reply_markup"] = serde_json::to_value(kb)?;
        }
        let _: serde_json::Value = self.call("editMessageText", &body).await?;
        Ok(())
    }

    pub async fn set_message_reaction(
        &self,
        chat_id: i64,
        message_id: i32,
        emoji: &str,
    ) -> Result<()> {
        let trimmed = emoji.trim();
        let reaction = if let Some(custom_id) = trimmed.strip_prefix("custom:") {
            serde_json::json!([{
                "type": "custom_emoji",
                "custom_emoji_id": custom_id.trim(),
            }])
        } else {
            serde_json::json!([{
                "type": "emoji",
                "emoji": trimmed,
            }])
        };
        let body = serde_json::json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "reaction": reaction,
        });
        let _: serde_json::Value = self.call("setMessageReaction", &body).await?;
        Ok(())
    }

    pub async fn answer_callback_query(
        &self,
        callback_query_id: &str,
        text: Option<&str>,
    ) -> Result<()> {
        let mut body = serde_json::json!({
            "callback_query_id": callback_query_id,
        });
        if let Some(t) = text {
            body["text"] = serde_json::json!(truncate_chars(t, 180));
        }
        let _: serde_json::Value = self.call("answerCallbackQuery", &body).await?;
        Ok(())
    }
}

/// Keeps HTML well below Telegram's 4096 UTF-16 limit without slicing inside a tag.
fn clamp_bot_api_html(html: &str) -> String {
    if html.encode_utf16().count() <= 3900 {
        return html.to_string();
    }
    let mut cut = truncate_chars(html, 3600);
    // Avoid leaving an unclosed HTML tag at the end
    if let Some(lt) = cut.rfind('<') {
        if cut[lt..].find('>').is_none() {
            cut.truncate(lt);
        }
    }
    cut.push_str("\n… [truncated]");
    cut
}

/// Builds a clickable Telegram deep link back to the originating chat/topic/message.
pub fn build_telegram_origin_url(
    chat_id: i64,
    thread_id: Option<i64>,
    msg_id: Option<i32>,
    username: Option<&str>,
) -> Option<String> {
    if let Some(uname) = username.map(str::trim).filter(|s| !s.is_empty()) {
        return match (thread_id.filter(|&t| t > 0), msg_id.filter(|&m| m > 0)) {
            (Some(t), Some(m)) => Some(format!("https://t.me/{uname}/{t}/{m}")),
            (None, Some(m)) => Some(format!("https://t.me/{uname}/{m}")),
            (Some(t), None) => Some(format!("https://t.me/{uname}/{t}")),
            (None, None) => Some(format!("https://t.me/{uname}")),
        };
    }
    // Supergroup / channel internal ID (-100xxxxxxxxxx -> xxxxxxxxxx)
    if let Some(internal) = chat_id.to_string().strip_prefix("-100") {
        return match (thread_id.filter(|&t| t > 0), msg_id.filter(|&m| m > 0)) {
            (Some(t), Some(m)) => Some(format!("https://t.me/c/{internal}/{t}/{m}")),
            (None, Some(m)) => Some(format!("https://t.me/c/{internal}/{m}")),
            (Some(t), None) => Some(format!("https://t.me/c/{internal}/{t}")),
            (None, None) => Some(format!("https://t.me/c/{internal}/1")),
        };
    }
    None
}
