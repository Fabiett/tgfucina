use crate::db::{Db, WorkerBotRow};
use crate::format::{brand_bot_message, DEFAULT_REACTION_EMOJI};
use crate::tg::bot_api::{BotApiClient, BotCallbackQuery, BotMe, BotMessage, InlineKeyboard};
use crate::tg::{
    HistoryQuery, ScriptScope, SendOpts, TgChat, TgGateway, TgMessage, TgTopic, TgUser,
};
use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use tokio::task::JoinHandle;

/// Gateway implementation for a specific `bot:<alias>` worker bot.
/// - Public writes (`send_message`, `edit_message`, `react_message`) execute through the Worker Bot's Bot API token
///   (stamping `⚒️ tgfucina` on all public messages and recording `bot_sent_messages`).
/// - Read-only history operations (`get_messages`, `get_message_by_id`, `search_messages`, dialogs/topics)
///   delegate to the whitelisted Userbot MTProto `TgGateway` (strictly scoped to the script's whitelisted chat/topic).
pub struct WorkerBotGateway {
    pub alias: String,
    pub bot_user: TgUser,
    api: BotApiClient,
    userbot_reader: Arc<dyn TgGateway>,
    db: Db,
}

impl WorkerBotGateway {
    pub fn new(
        alias: String,
        me: &BotMe,
        api: BotApiClient,
        userbot_reader: Arc<dyn TgGateway>,
        db: Db,
    ) -> Self {
        Self {
            alias,
            bot_user: TgUser {
                id: me.id,
                first_name: me.first_name.clone(),
                last_name: None,
                username: me.username.clone(),
                is_bot: true,
            },
            api,
            userbot_reader,
            db,
        }
    }

    /// Sends a message with optional inline keyboard buttons through this Worker Bot.
    pub async fn send_message_with_buttons(
        &self,
        scope: &ScriptScope,
        html: &str,
        opts: SendOpts,
        buttons: Option<&InlineKeyboard>,
    ) -> Result<i32> {
        let stamped = brand_bot_message(opts.script_label.as_deref(), html, Some("html"));
        let msg_id = self
            .api
            .send_message(
                scope.chat_id,
                scope.thread_id,
                &stamped,
                opts.reply_to,
                buttons,
                opts.silent,
            )
            .await?;
        let _ = self
            .db
            .record_bot_sent_message(scope.chat_id, msg_id, opts.script_id)
            .await;
        Ok(msg_id)
    }

    pub async fn answer_callback(&self, callback_id: &str, text: Option<&str>) {
        let _ = self.api.answer_callback_query(callback_id, text).await;
    }
}

#[async_trait]
impl TgGateway for WorkerBotGateway {
    async fn is_authorized(&self) -> Result<bool> {
        Ok(true)
    }

    async fn self_user(&self) -> Result<TgUser> {
        Ok(self.bot_user.clone())
    }

    async fn list_dialogs(&self, limit: usize) -> Result<Vec<TgChat>> {
        self.userbot_reader.list_dialogs(limit).await
    }

    async fn list_forum_topics(&self, chat_id: i64, limit: usize) -> Result<Vec<TgTopic>> {
        self.userbot_reader.list_forum_topics(chat_id, limit).await
    }

    async fn get_messages(
        &self,
        scope: &ScriptScope,
        query: HistoryQuery,
    ) -> Result<Vec<TgMessage>> {
        self.userbot_reader.get_messages(scope, query).await
    }

    async fn get_message_by_id(&self, chat_id: i64, msg_id: i32) -> Result<Option<TgMessage>> {
        self.userbot_reader.get_message_by_id(chat_id, msg_id).await
    }

    async fn search_messages(
        &self,
        scope: &ScriptScope,
        query: &str,
        limit: usize,
    ) -> Result<Vec<TgMessage>> {
        self.userbot_reader
            .search_messages(scope, query, limit)
            .await
    }

    async fn send_message(
        &self,
        scope: &ScriptScope,
        text: &str,
        opts: SendOpts,
    ) -> Result<i32> {
        self.send_message_with_buttons(scope, text, opts, None).await
    }

    async fn edit_message(
        &self,
        scope: &ScriptScope,
        msg_id: i32,
        text: &str,
        opts: SendOpts,
    ) -> Result<()> {
        if let Some(sid) = opts.script_id {
            let owned = self
                .db
                .is_bot_sent_message(scope.chat_id, msg_id, Some(sid))
                .await?;
            if !owned {
                bail!(
                    "PermissionDenied: Worker bot '{}' can only edit messages sent by script #{sid} (msg #{msg_id} is not owned).",
                    self.alias
                );
            }
        }
        let stamped = brand_bot_message(opts.script_label.as_deref(), text, Some("html"));
        self.api
            .edit_message_text(scope.chat_id, msg_id, &stamped, None)
            .await
    }

    async fn react(&self, scope: &ScriptScope, msg_id: i32, emoji: &str) -> Result<()> {
        let trimmed = emoji.trim();
        let chosen = if trimmed.is_empty() {
            DEFAULT_REACTION_EMOJI
        } else {
            trimmed
        };
        self.api
            .set_message_reaction(scope.chat_id, msg_id, chosen)
            .await
    }

    async fn send_saved_message(&self, text: &str) -> Result<i32> {
        self.userbot_reader.send_saved_message(text).await
    }

    async fn edit_saved_message(&self, msg_id: i32, text: &str) -> Result<()> {
        self.userbot_reader.edit_saved_message(msg_id, text).await
    }
}

/// Callback invoked whenever a Worker Bot receives a live group/chat message or inline button press.
#[async_trait]
pub trait WorkerEventSink: Send + Sync {
    async fn on_worker_message(&self, alias: &str, msg: TgMessage);
    async fn on_worker_callback(&self, alias: &str, cb: BotCallbackQuery);
}

struct RunningWorker {
    gateway: Arc<WorkerBotGateway>,
    bot_id: i64,
    task: Option<JoinHandle<()>>,
}

pub struct WorkerPool {
    db: Db,
    userbot_reader: Arc<dyn TgGateway>,
    force_ipv4: bool,
    workers: RwLock<HashMap<String, RunningWorker>>,
    sink: RwLock<Option<Arc<dyn WorkerEventSink>>>,
    shared_control_bot_id: RwLock<Option<i64>>,
}

impl WorkerPool {
    pub fn new(db: Db, userbot_reader: Arc<dyn TgGateway>, force_ipv4: bool) -> Arc<Self> {
        Arc::new(Self {
            db,
            userbot_reader,
            force_ipv4,
            workers: RwLock::new(HashMap::new()),
            sink: RwLock::new(None),
            shared_control_bot_id: RwLock::new(None),
        })
    }

    pub async fn set_shared_control_bot_id(&self, bot_id: Option<i64>) {
        *self.shared_control_bot_id.write().await = bot_id;
    }

    pub async fn alias_for_bot_id(&self, bot_id: i64) -> Option<String> {
        let map = self.workers.read().await;
        map.iter()
            .find(|(_, w)| w.bot_id == bot_id)
            .map(|(alias, _)| alias.clone())
    }

    pub async fn set_sink(&self, sink: Arc<dyn WorkerEventSink>) {
        *self.sink.write().await = Some(sink);
    }

    pub async fn get_gateway(&self, alias: &str) -> Option<Arc<WorkerBotGateway>> {
        self.workers
            .read()
            .await
            .get(&alias.trim().to_lowercase())
            .map(|w| w.gateway.clone())
    }

    pub async fn active_aliases(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.workers.read().await.keys().cloned().collect();
        keys.sort();
        keys
    }

    /// Tests a candidate bot token via `getMe` without mutating state.
    pub async fn test_token(&self, token: &str) -> Result<BotMe> {
        let api = BotApiClient::new(token.trim(), self.force_ipv4)?;
        api.get_me().await
    }

    /// Seeds env-configured worker bots into SQLite and reconciles running polling tasks.
    pub async fn seed_and_start_all(
        self: &Arc<Self>,
        env_workers: &[(String, crate::config::SecretString)],
    ) {
        for (alias, token) in env_workers {
            if let Ok(None) = self.db.get_worker_bot(alias).await {
                if let Err(err) = self.db.upsert_worker_bot(alias, token.expose(), true).await {
                    tracing::warn!(alias, error = %err, "Failed seeding worker bot from WORKER_BOTS");
                }
            }
        }
        self.reconcile().await;
    }

    /// Starts enabled worker bots from SQLite and stops disabled/removed ones.
    pub async fn reconcile(self: &Arc<Self>) {
        let rows = match self.db.list_worker_bots().await {
            Ok(r) => r,
            Err(err) => {
                tracing::error!(error = %err, "Failed listing worker_bots for reconcile");
                return;
            }
        };

        let enabled_aliases: std::collections::HashSet<String> = rows
            .iter()
            .filter(|r| r.enabled != 0)
            .map(|r| r.alias.to_lowercase())
            .collect();

        // Stop workers no longer enabled
        {
            let mut map = self.workers.write().await;
            let to_remove: Vec<String> = map
                .keys()
                .filter(|k| !enabled_aliases.contains(*k))
                .cloned()
                .collect();
            for alias in to_remove {
                if let Some(running) = map.remove(&alias) {
                    if let Some(task) = running.task {
                        task.abort();
                    }
                    let _ = self
                        .db
                        .update_worker_bot_runtime(&alias, None, None, None, "stopped", None)
                        .await;
                    tracing::info!(alias, "Stopped worker bot");
                }
            }
        }

        // Start enabled workers not yet running
        for row in rows.into_iter().filter(|r| r.enabled != 0) {
            let key = row.alias.to_lowercase();
            if self.workers.read().await.contains_key(&key) {
                continue;
            }
            if let Err(err) = self.start_worker_row(row).await {
                tracing::warn!(alias = %key, error = %err, "Failed starting worker bot");
            }
        }
    }

    pub async fn restart_worker(self: &Arc<Self>, alias: &str) -> Result<()> {
        let key = alias.trim().to_lowercase();
        if let Some(running) = self.workers.write().await.remove(&key) {
            if let Some(task) = running.task {
                task.abort();
            }
        }
        let row = self
            .db
            .get_worker_bot(&key)
            .await?
            .ok_or_else(|| anyhow!("Worker bot '{key}' not found"))?;
        if row.enabled != 0 {
            self.start_worker_row(row).await?;
        } else {
            let _ = self
                .db
                .update_worker_bot_runtime(&key, None, None, None, "stopped", None)
                .await;
        }
        Ok(())
    }

    async fn start_worker_row(self: &Arc<Self>, row: WorkerBotRow) -> Result<()> {
        let alias = row.alias.to_lowercase();
        let api = match BotApiClient::new(&row.token, self.force_ipv4) {
            Ok(c) => c,
            Err(err) => {
                let _ = self
                    .db
                    .update_worker_bot_runtime(
                        &alias,
                        None,
                        None,
                        None,
                        "error",
                        Some(&err.to_string()),
                    )
                    .await;
                return Err(err);
            }
        };

        let me = match api.get_me().await {
            Ok(m) => m,
            Err(err) => {
                let _ = self
                    .db
                    .update_worker_bot_runtime(
                        &alias,
                        None,
                        None,
                        None,
                        "error",
                        Some(&err.to_string()),
                    )
                    .await;
                return Err(err);
            }
        };

        let _ = self
            .db
            .update_worker_bot_runtime(
                &alias,
                Some(me.id),
                me.username.as_deref(),
                Some(&me.first_name),
                "online",
                None,
            )
            .await;

        tracing::info!(
            alias = %alias,
            bot_id = me.id,
            username = ?me.username,
            "Worker bot online"
        );

        let gateway = Arc::new(WorkerBotGateway::new(
            alias.clone(),
            &me,
            api.clone(),
            self.userbot_reader.clone(),
            self.db.clone(),
        ));

        let shared_with_control = *self.shared_control_bot_id.read().await == Some(me.id);
        let task = if shared_with_control {
            tracing::info!(
                alias = %alias,
                bot_id = me.id,
                "Worker bot shares token with Control Bot — multiplexing single getUpdates stream"
            );
            None
        } else {
            let pool_ref = self.clone();
            let poll_alias = alias.clone();
            let bot_uid = me.id;
            Some(tokio::spawn(async move {
                let mut offset: i64 = 0;
                loop {
                    match api.get_updates(offset, 25).await {
                        Ok(updates) => {
                            for upd in updates {
                                offset = upd.update_id + 1;
                                if let Some(msg) = upd.message {
                                    // Ignore forwarded messages and self-messages
                                    if msg.is_forwarded() {
                                        continue;
                                    }
                                    if msg.from.as_ref().is_some_and(|u| u.id == bot_uid) {
                                        continue;
                                    }
                                    let tg_msg = convert_bot_message(&msg);
                                    if let Some(sink) = pool_ref.sink.read().await.clone() {
                                        sink.on_worker_message(&poll_alias, tg_msg).await;
                                    }
                                } else if let Some(cb) = upd.callback_query {
                                    if let Some(sink) = pool_ref.sink.read().await.clone() {
                                        sink.on_worker_callback(&poll_alias, cb).await;
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(alias = %poll_alias, error = %err, "Worker bot getUpdates failed; retrying in 5s");
                            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                        }
                    }
                }
            }))
        };

        self.workers.write().await.insert(
            alias,
            RunningWorker {
                gateway,
                bot_id: me.id,
                task,
            },
        );
        Ok(())
    }
}

pub fn convert_bot_message(msg: &BotMessage) -> TgMessage {
    let sender = msg.from.as_ref();
    TgMessage {
        id: msg.message_id,
        chat_id: msg.chat.id,
        thread_id: msg.message_thread_id.unwrap_or(0),
        sender_id: sender.map(|u| u.id),
        sender_name: sender
            .map(|u| u.display_name())
            .unwrap_or_else(|| "Unknown".to_string()),
        sender_username: sender.and_then(|u| u.username.clone()),
        sender_is_bot: sender.is_some_and(|u| u.is_bot),
        text: msg.effective_text(),
        date_unix: msg.date,
        outgoing: false,
        is_forwarded: msg.is_forwarded(),
        reply_to_msg_id: msg.reply_to_message.as_ref().map(|r| r.message_id),
        reactions: Vec::new(),
    }
}
