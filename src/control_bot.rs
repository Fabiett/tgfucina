use crate::db::{ControlBotTopicRow, Db};
use crate::format::escape_html;
use crate::tg::bot_api::{build_telegram_origin_url, BotApiClient, BotUpdate, InlineKeyboard};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};

/// The 6 dedicated DM Forum Topics in the owner's private Control Bot chat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlTopic {
    Proposals,
    Ask,
    Logs,
    Shadow,
    Alerts,
    Notifications,
}

impl ControlTopic {
    pub const ALL: [ControlTopic; 6] = [
        ControlTopic::Proposals,
        ControlTopic::Ask,
        ControlTopic::Logs,
        ControlTopic::Shadow,
        ControlTopic::Alerts,
        ControlTopic::Notifications,
    ];

    pub fn key(&self) -> &'static str {
        match self {
            Self::Proposals => "proposals",
            Self::Ask => "ask",
            Self::Logs => "logs",
            Self::Shadow => "shadow",
            Self::Alerts => "alerts",
            Self::Notifications => "notifications",
        }
    }

    pub fn title(&self) -> &'static str {
        match self {
            Self::Proposals => "Proposals & Planning",
            Self::Ask => "Ask & Q&A",
            Self::Logs => "Execution Logs",
            Self::Shadow => "Shadow Output",
            Self::Alerts => "Alerts & Self-Healing",
            Self::Notifications => "Script Notifications",
        }
    }

    pub fn badge(&self) -> &'static str {
        match self {
            Self::Proposals => "📋 Proposals & Planning",
            Self::Ask => "💬 Ask & Q&A",
            Self::Logs => "📜 Execution Logs",
            Self::Shadow => "👻 Shadow Output",
            Self::Alerts => "🚨 Alerts & Self-Healing",
            Self::Notifications => "🔔 Script Notifications",
        }
    }

    /// Standard Telegram forum topic icon RGB color integers.
    pub fn icon_color(&self) -> i64 {
        match self {
            Self::Proposals => 0x6FB9F0,     // blue
            Self::Ask => 0x8EEE98,           // green
            Self::Logs => 0xFFD67E,          // yellow
            Self::Shadow => 0xCB86DB,        // purple
            Self::Alerts => 0xFB6F5F,        // red
            Self::Notifications => 0xFF93B2, // pink
        }
    }
}

/// Originating chat/topic/message reference included on every Control Bot message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OriginRef {
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub msg_id: Option<i32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ControlSentRecord {
    pub id: i32,
    pub topic: ControlTopic,
    pub html: String,
    pub has_buttons: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ControlBotStatus {
    pub configured: bool,
    pub username: Option<String>,
    pub owner_user_id: Option<i64>,
    pub threaded_mode: bool,
    pub topics: Vec<ControlBotTopicRow>,
    pub last_error: Option<String>,
}

pub struct ControlBot {
    api: Option<BotApiClient>,
    db: Db,
    owner_user_id: RwLock<Option<i64>>,
    bot_id: RwLock<Option<i64>>,
    bot_username: RwLock<Option<String>>,
    topics: RwLock<HashMap<ControlTopic, i64>>,
    threaded_mode: AtomicBool,
    last_error: RwLock<Option<String>>,
    /// In-memory record of sent messages (also lets offline tests inspect Control Bot deliveries).
    pub sent_log: Mutex<Vec<ControlSentRecord>>,
    next_mock_id: Mutex<i32>,
}

impl ControlBot {
    pub fn new_disabled(db: Db) -> Arc<Self> {
        Arc::new(Self {
            api: None,
            db,
            owner_user_id: RwLock::new(None),
            bot_id: RwLock::new(None),
            bot_username: RwLock::new(None),
            topics: RwLock::new(HashMap::new()),
            threaded_mode: AtomicBool::new(false),
            last_error: RwLock::new(None),
            sent_log: Mutex::new(Vec::new()),
            next_mock_id: Mutex::new(100),
        })
    }

    pub fn new(
        token: &str,
        owner_user_id: Option<i64>,
        db: Db,
        force_ipv4: bool,
    ) -> Result<Arc<Self>> {
        let api = BotApiClient::new(token, force_ipv4)?;
        Ok(Arc::new(Self {
            api: Some(api),
            db,
            owner_user_id: RwLock::new(owner_user_id),
            bot_id: RwLock::new(None),
            bot_username: RwLock::new(None),
            topics: RwLock::new(HashMap::new()),
            threaded_mode: AtomicBool::new(false),
            last_error: RwLock::new(None),
            sent_log: Mutex::new(Vec::new()),
            next_mock_id: Mutex::new(100),
        }))
    }

    pub fn is_configured(&self) -> bool {
        self.api.is_some()
    }

    pub fn api_client(&self) -> Option<BotApiClient> {
        self.api.clone()
    }

    pub async fn owner_id(&self) -> Option<i64> {
        *self.owner_user_id.read().await
    }

    pub async fn bot_id(&self) -> Option<i64> {
        *self.bot_id.read().await
    }

    pub async fn topic_thread_id(&self, topic: ControlTopic) -> Option<i64> {
        self.topics.read().await.get(&topic).copied()
    }

    pub async fn set_owner_if_unset(&self, owner_id: i64) {
        let mut guard = self.owner_user_id.write().await;
        if guard.is_none() {
            *guard = Some(owner_id);
        }
    }

    /// Initializes the Control Bot: verifies `getMe`, loads existing DM topics from SQLite,
    /// and creates any missing topics via Bot API `createForumTopic` (gracefully falling back
    /// to unthreaded DM if Threaded Mode is not yet enabled in BotFather).
    pub async fn initialize(&self, default_owner_id: i64) {
        self.set_owner_if_unset(default_owner_id).await;
        let Some(ref api) = self.api else {
            return;
        };

        match api.get_me().await {
            Ok(me) => {
                *self.bot_id.write().await = Some(me.id);
                *self.bot_username.write().await = me.username.clone();
                tracing::info!(
                    bot_id = me.id,
                    username = ?me.username,
                    "Control Bot authenticated"
                );
            }
            Err(err) => {
                let msg = format!("Control Bot getMe failed: {err}");
                tracing::error!("{msg}");
                *self.last_error.write().await = Some(msg);
                return;
            }
        }

        let Some(owner_id) = self.owner_id().await else {
            return;
        };

        // Load previously persisted DM topics first
        if let Ok(rows) = self.db.list_control_topics().await {
            let mut map = self.topics.write().await;
            for row in rows {
                for t in ControlTopic::ALL {
                    if t.key() == row.topic_key && row.thread_id > 0 {
                        map.insert(t, row.thread_id);
                    }
                }
            }
        }

        let mut all_ready = true;
        for topic in ControlTopic::ALL {
            if self.topics.read().await.contains_key(&topic) {
                continue;
            }
            match api
                .create_forum_topic(owner_id, topic.title(), Some(topic.icon_color()))
                .await
            {
                Ok(thread_id) => {
                    self.topics.write().await.insert(topic, thread_id);
                    let _ = self
                        .db
                        .upsert_control_topic(topic.key(), thread_id, topic.title())
                        .await;
                    tracing::info!(
                        topic = topic.key(),
                        thread_id,
                        "Created Control Bot DM topic"
                    );
                }
                Err(err) => {
                    all_ready = false;
                    let note = format!(
                        "Could not create DM topic '{}' (enable Threaded Mode in @BotFather and send /start to Control Bot): {err}",
                        topic.title()
                    );
                    tracing::warn!("{note}");
                    *self.last_error.write().await = Some(note);
                    break;
                }
            }
        }

        let count = self.topics.read().await.len();
        self.threaded_mode
            .store(all_ready && count == ControlTopic::ALL.len(), Ordering::SeqCst);
        if all_ready && count == ControlTopic::ALL.len() {
            *self.last_error.write().await = None;
        }
    }

    pub async fn status(&self) -> ControlBotStatus {
        let topics = self.db.list_control_topics().await.unwrap_or_default();
        ControlBotStatus {
            configured: self.api.is_some(),
            username: self.bot_username.read().await.clone(),
            owner_user_id: *self.owner_user_id.read().await,
            threaded_mode: self.threaded_mode.load(Ordering::SeqCst),
            topics,
            last_error: self.last_error.read().await.clone(),
        }
    }

    /// Formats a clickable origin header (`📍 Chat › Topic`) for every Control Bot message.
    pub async fn format_origin_header(&self, origin: &OriginRef) -> String {
        let chat = self.db.get_chat(origin.chat_id).await.ok().flatten();
        let topic = match origin.thread_id.filter(|&t| t > 0) {
            Some(tid) => self.db.get_topic(origin.chat_id, tid).await.ok().flatten(),
            None => None,
        };
        let chat_title = chat
            .as_ref()
            .map(|c| c.title.clone())
            .unwrap_or_else(|| format!("chat {}", origin.chat_id));
        let topic_part = match (&topic, origin.thread_id.filter(|&t| t > 0)) {
            (Some(t), _) => format!(" › {}", t.title),
            (None, Some(tid)) => format!(" › topic #{tid}"),
            _ => String::new(),
        };
        let label = format!("{chat_title}{topic_part}");
        let url = build_telegram_origin_url(
            origin.chat_id,
            origin.thread_id,
            origin.msg_id,
            chat.as_ref().and_then(|c| c.username.as_deref()),
        );
        match url {
            Some(u) => format!("📍 <a href=\"{}\">{}</a>", escape_html(&u), escape_html(&label)),
            None => format!("📍 <b>{}</b> (<code>{}</code>)", escape_html(&label), origin.chat_id),
        }
    }

    async fn compose_html(&self, topic: ControlTopic, origin: Option<&OriginRef>, body: &str) -> String {
        let mut parts = Vec::new();
        if !self.threaded_mode.load(Ordering::SeqCst) {
            parts.push(format!("<b>{}</b>", topic.badge()));
        }
        if let Some(orig) = origin {
            parts.push(self.format_origin_header(orig).await);
        }
        parts.push(body.to_string());
        parts.join("\n")
    }

    /// Sends a message to the owner's Control Bot DM in the requested dedicated topic.
    pub async fn send(
        &self,
        topic: ControlTopic,
        origin: Option<&OriginRef>,
        html: &str,
        buttons: Option<&InlineKeyboard>,
    ) -> Result<i32> {
        let full_html = self.compose_html(topic, origin, html).await;
        let has_buttons = buttons.is_some_and(|b| !b.is_empty());

        if let (Some(ref api), Some(owner_id)) = (&self.api, self.owner_id().await) {
            let thread_id = self.topic_thread_id(topic).await;
            let res = api
                .send_message(owner_id, thread_id, &full_html, None, buttons, false)
                .await;
            match res {
                Ok(mid) => {
                    self.sent_log.lock().await.push(ControlSentRecord {
                        id: mid,
                        topic,
                        html: full_html,
                        has_buttons,
                    });
                    return Ok(mid);
                }
                Err(err) if thread_id.is_some() => {
                    // Fallback to unthreaded DM if topic was deleted/closed
                    tracing::warn!(
                        topic = topic.key(),
                        error = %err,
                        "Control Bot topic send failed; retrying in unthreaded DM"
                    );
                    let mid = api
                        .send_message(owner_id, None, &full_html, None, buttons, false)
                        .await?;
                    self.sent_log.lock().await.push(ControlSentRecord {
                        id: mid,
                        topic,
                        html: full_html,
                        has_buttons,
                    });
                    return Ok(mid);
                }
                Err(err) => return Err(err),
            }
        }

        // Offline / test mode capture
        let mut id_guard = self.next_mock_id.lock().await;
        *id_guard += 1;
        let mid = *id_guard;
        self.sent_log.lock().await.push(ControlSentRecord {
            id: mid,
            topic,
            html: full_html,
            has_buttons,
        });
        Ok(mid)
    }

    /// Edits an existing Control Bot message in place (used for instant `⏳` progress updates and `.help` tabs).
    pub async fn edit(
        &self,
        topic: ControlTopic,
        msg_id: i32,
        origin: Option<&OriginRef>,
        html: &str,
        buttons: Option<&InlineKeyboard>,
    ) -> Result<()> {
        let full_html = self.compose_html(topic, origin, html).await;
        let has_buttons = buttons.is_some_and(|b| !b.is_empty());

        if let (Some(ref api), Some(owner_id)) = (&self.api, self.owner_id().await) {
            api.edit_message_text(owner_id, msg_id, &full_html, buttons)
                .await?;
        }
        self.sent_log.lock().await.push(ControlSentRecord {
            id: msg_id,
            topic,
            html: full_html,
            has_buttons,
        });
        Ok(())
    }

    pub async fn answer_callback(&self, callback_id: &str, text: Option<&str>) {
        if let Some(ref api) = self.api {
            let _ = api.answer_callback_query(callback_id, text).await;
        }
    }

    /// Helper to poll Control Bot updates (used by main background loop).
    pub async fn poll_updates(&self, offset: i64) -> Result<Vec<BotUpdate>> {
        let Some(ref api) = self.api else {
            return Ok(Vec::new());
        };
        api.get_updates(offset, 25).await
    }
}
