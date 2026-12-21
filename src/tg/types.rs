use serde::{Deserialize, Serialize};

/// Canonical thread ID for the General topic or a non-forum chat.
pub const GENERAL_THREAD_ID: i64 = 0;

/// Target scope to which a sandboxed script is strictly locked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptScope {
    pub chat_id: i64,
    /// `None` means the entire chat; `Some(0)` means General; `Some(id > 0)` means a specific forum topic.
    pub thread_id: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TgUser {
    pub id: i64,
    pub first_name: String,
    pub last_name: Option<String>,
    pub username: Option<String>,
    pub is_bot: bool,
}

impl TgUser {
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TgChat {
    pub chat_id: i64,
    pub access_hash: Option<i64>,
    pub chat_type: String,
    pub title: String,
    pub username: Option<String>,
    pub is_forum: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TgTopic {
    pub chat_id: i64,
    pub thread_id: i64,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TgReactionCount {
    pub emoji: String,
    pub count: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TgMessage {
    pub id: i32,
    pub chat_id: i64,
    pub thread_id: i64,
    pub sender_id: Option<i64>,
    pub sender_name: String,
    pub sender_username: Option<String>,
    pub sender_is_bot: bool,
    pub text: String,
    pub date_unix: i64,
    pub outgoing: bool,
    #[serde(default)]
    pub is_forwarded: bool,
    pub reply_to_msg_id: Option<i32>,
    pub reactions: Vec<TgReactionCount>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HistoryQuery {
    pub limit: usize,
    pub offset_id: Option<i32>,
    pub min_id: Option<i32>,
    pub since_unix: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SendOpts {
    pub parse_mode: Option<String>,
    pub reply_to: Option<i32>,
    pub silent: bool,
    /// Optional script slug stamped into the Rust-enforced `⚒️ tgfucina · <label>` badge.
    #[serde(default)]
    pub script_label: Option<String>,
    /// Optional script ID recorded in `bot_sent_messages` to restrict `edit_message`.
    #[serde(default)]
    pub script_id: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum AuthStateSummary {
    Disconnected,
    Unauthorized,
    AwaitingCode { phone: String },
    AwaitingPassword { hint: Option<String> },
    Authorized { user: TgUser },
}
