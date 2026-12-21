use crate::db::Db;
use crate::format::{brand_bot_message, BOT_REACTION_EMOJI};
use crate::tg::auth::user_from_grammers;
use crate::tg::types::{
    HistoryQuery, ScriptScope, SendOpts, TgChat, TgMessage, TgReactionCount, TgTopic, TgUser,
    GENERAL_THREAD_ID,
};
use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use grammers_client::message::InputMessage;
use grammers_client::peer::Peer;
use grammers_client::{Client, InvocationError};
use grammers_session::types::{PeerAuth, PeerId, PeerKind, PeerRef};
use grammers_tl_types as tl;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

/// Trait abstracting Telegram MTProto operations so the sandbox, runner, commands,
/// and dashboard can be thoroughly tested offline with `MockTgGateway`.
#[async_trait]
pub trait TgGateway: Send + Sync {
    async fn is_authorized(&self) -> Result<bool>;
    async fn self_user(&self) -> Result<TgUser>;
    async fn list_dialogs(&self, limit: usize) -> Result<Vec<TgChat>>;
    async fn list_forum_topics(&self, chat_id: i64, limit: usize) -> Result<Vec<TgTopic>>;
    async fn get_messages(&self, scope: &ScriptScope, req: HistoryQuery)
        -> Result<Vec<TgMessage>>;
    async fn get_message_by_id(&self, chat_id: i64, msg_id: i32) -> Result<Option<TgMessage>>;
    async fn search_messages(
        &self,
        scope: &ScriptScope,
        query: &str,
        limit: usize,
    ) -> Result<Vec<TgMessage>>;
    async fn send_message(&self, scope: &ScriptScope, text: &str, opts: SendOpts) -> Result<i32>;
    async fn edit_message(
        &self,
        scope: &ScriptScope,
        msg_id: i32,
        text: &str,
        opts: SendOpts,
    ) -> Result<()>;
    /// Reacts strictly with the robot emoji (`🤖`) enforced in Rust so reactions cannot impersonate the owner.
    async fn react(&self, scope: &ScriptScope, msg_id: i32) -> Result<()>;
    async fn send_saved_message(&self, text: &str) -> Result<i32>;
}

/// Global sliding-window rate limiter protecting the personal MTProto account from FloodWait bans.
struct MtprotoWriteLimiter {
    limit_per_min: u32,
    hits: Mutex<VecDeque<Instant>>,
}

impl MtprotoWriteLimiter {
    fn new(limit_per_min: u32) -> Self {
        Self {
            limit_per_min: limit_per_min.max(1),
            hits: Mutex::new(VecDeque::new()),
        }
    }

    async fn check_and_record(&self) -> Result<()> {
        let now = Instant::now();
        let window = Duration::from_secs(60);
        let mut hits = self.hits.lock().await;
        while let Some(&front) = hits.front() {
            if now.duration_since(front) >= window {
                hits.pop_front();
            } else {
                break;
            }
        }
        if hits.len() >= self.limit_per_min as usize {
            let wait_secs = window
                .saturating_sub(now.duration_since(*hits.front().unwrap()))
                .as_secs()
                .max(1);
            bail!("Global MTProto write rate limit exceeded ({}/min); retry in {wait_secs}s", self.limit_per_min);
        }
        hits.push_back(now);
        Ok(())
    }
}

pub struct GrammersGateway {
    client: Client,
    db: Db,
    write_limiter: MtprotoWriteLimiter,
}

impl GrammersGateway {
    pub fn new(client: Client, db: Db, write_limit_per_min: u32) -> Self {
        Self {
            client,
            db,
            write_limiter: MtprotoWriteLimiter::new(write_limit_per_min),
        }
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    async fn resolve_peer_ref(&self, chat_id: i64) -> Result<PeerRef> {
        let peer_id = PeerId::from_bot_api_dialog_id(chat_id)
            .ok_or_else(|| anyhow!("Invalid Telegram dialog ID: {chat_id}"))?;

        if let Some(chat) = self.db.get_chat(chat_id).await? {
            if let Some(hash) = chat.access_hash {
                return Ok(PeerRef {
                    id: peer_id,
                    auth: PeerAuth::from_hash(hash),
                });
            }
        }

        // Refresh dialogs once to populate access_hash cache if unknown
        let _ = self.list_dialogs(100).await;
        if let Some(chat) = self.db.get_chat(chat_id).await? {
            if let Some(hash) = chat.access_hash {
                return Ok(PeerRef {
                    id: peer_id,
                    auth: PeerAuth::from_hash(hash),
                });
            }
        }

        // Fallback to ambient authority (works for basic chats and cached session peers)
        Ok(PeerRef {
            id: peer_id,
            auth: PeerAuth::default(),
        })
    }

    fn map_invocation_err(op: &str, err: InvocationError) -> anyhow::Error {
        if let InvocationError::Rpc(ref rpc) = err {
            if rpc.name == "FLOOD_WAIT" {
                let secs = rpc.value.unwrap_or(30);
                return anyhow!(
                    "Telegram FLOOD_WAIT ({secs}s) during {op}; script aborted safely to protect account"
                );
            }
        }
        anyhow!("Telegram MTProto error during {op}: {err}")
    }
}

#[async_trait]
impl TgGateway for GrammersGateway {
    async fn is_authorized(&self) -> Result<bool> {
        self.client
            .is_authorized()
            .await
            .map_err(|e| Self::map_invocation_err("is_authorized", e))
    }

    async fn self_user(&self) -> Result<TgUser> {
        let me = self
            .client
            .get_me()
            .await
            .map_err(|e| Self::map_invocation_err("get_me", e))?;
        Ok(user_from_grammers(&me))
    }

    async fn list_dialogs(&self, limit: usize) -> Result<Vec<TgChat>> {
        let mut iter = self.client.iter_dialogs().limit(limit.clamp(1, 300));
        let mut out = Vec::new();
        while let Some(dialog) = iter
            .next()
            .await
            .map_err(|e| Self::map_invocation_err("iter_dialogs", e))?
        {
            let peer = dialog.peer();
            let Some(chat_id) = peer.id().bot_api_dialog_id() else {
                continue;
            };
            let access_hash = peer
                .to_ref()
                .await
                .ok()
                .flatten()
                .map(|r| r.auth.hash());

            let (chat_type, is_forum) = match peer {
                Peer::User(_) => ("private".to_string(), false),
                Peer::Group(g) => {
                    let is_forum = match &g.raw {
                        tl::enums::Chat::Channel(ch) => ch.forum,
                        _ => false,
                    };
                    let kind = match &g.raw {
                        tl::enums::Chat::Channel(_) => "supergroup",
                        _ => "group",
                    };
                    (kind.to_string(), is_forum)
                }
                Peer::Channel(c) => {
                    let is_forum = c.raw.forum;
                    ("channel".to_string(), is_forum)
                }
                Peer::Community(_) => ("community".to_string(), false),
            };

            let title = peer
                .name()
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("Chat {chat_id}"));
            let username = peer.username().map(str::to_string);

            let _ = self
                .db
                .upsert_chat(
                    chat_id,
                    access_hash,
                    &chat_type,
                    &title,
                    username.as_deref(),
                    is_forum,
                )
                .await;

            out.push(TgChat {
                chat_id,
                access_hash,
                chat_type,
                title,
                username,
                is_forum,
            });
        }
        Ok(out)
    }

    async fn list_forum_topics(&self, chat_id: i64, limit: usize) -> Result<Vec<TgTopic>> {
        let peer_ref = self.resolve_peer_ref(chat_id).await?;
        if peer_ref.id.kind() != PeerKind::Channel {
            return Ok(vec![TgTopic {
                chat_id,
                thread_id: GENERAL_THREAD_ID,
                title: "General".to_string(),
            }]);
        }

        let res = self
            .client
            .invoke(&tl::functions::messages::GetForumTopics {
                peer: peer_ref.into(),
                q: None,
                offset_date: 0,
                offset_id: 0,
                offset_topic: 0,
                limit: limit.clamp(1, 100) as i32,
            })
            .await
            .map_err(|e| Self::map_invocation_err("get_forum_topics", e))?;

        let tl::enums::messages::ForumTopics::Topics(ft) = res;
        let mut topics = Vec::new();
        for t in ft.topics {
            if let tl::enums::ForumTopic::Topic(topic) = t {
                let thread_id = if topic.id == 1 {
                    GENERAL_THREAD_ID
                } else {
                    topic.id as i64
                };
                let _ = self.db.upsert_topic(chat_id, thread_id, &topic.title).await;
                topics.push(TgTopic {
                    chat_id,
                    thread_id,
                    title: topic.title,
                });
            }
        }
        Ok(topics)
    }

    async fn get_messages(
        &self,
        scope: &ScriptScope,
        req: HistoryQuery,
    ) -> Result<Vec<TgMessage>> {
        let peer_ref = self.resolve_peer_ref(scope.chat_id).await?;
        let target_limit = req.limit.clamp(1, 500);
        let mut results = Vec::new();

        // If locked to a specific forum topic (> 0), use messages.getReplies to fetch
        // strictly messages belonging to that topic without scanning the entire supergroup.
        if let Some(thread_id) = scope.thread_id.filter(|&t| t > 0) {
            let mut offset_id = req.offset_id.unwrap_or(0);
            let min_id = req.min_id.unwrap_or(0);
            let mut pages = 0usize;

            while results.len() < target_limit && pages < 10 {
                pages += 1;
                let batch = (target_limit - results.len()).min(100) as i32;
                let raw = self
                    .client
                    .invoke(&tl::functions::messages::GetReplies {
                        peer: peer_ref.into(),
                        msg_id: thread_id as i32,
                        offset_id,
                        offset_date: 0,
                        add_offset: 0,
                        limit: batch,
                        max_id: 0,
                        min_id,
                        hash: 0,
                    })
                    .await
                    .map_err(|e| Self::map_invocation_err("get_replies", e))?;

                let (msgs, users, _chats) = unpack_tl_messages(raw);
                if msgs.is_empty() {
                    break;
                }
                let user_map = build_user_lookup(&users);
                let mut oldest_id = offset_id;
                let mut hit_since = false;

                for m in msgs {
                    let converted = convert_raw_tl_message(scope.chat_id, &m, &user_map);
                    if let Some(msg) = converted {
                        oldest_id = msg.id;
                        if let Some(since) = req.since_unix {
                            if msg.date_unix < since {
                                hit_since = true;
                                break;
                            }
                        }
                        results.push(msg);
                        if results.len() >= target_limit {
                            break;
                        }
                    }
                }
                if hit_since || oldest_id == offset_id || oldest_id == 0 {
                    break;
                }
                offset_id = oldest_id;
            }
            return Ok(results);
        }

        // Whole chat or General topic (thread_id == None or Some(0))
        let mut iter = self.client.iter_messages(peer_ref);
        if let Some(oid) = req.offset_id {
            iter = iter.offset_id(oid);
        }
        // Scan a bit further if filtering strictly to General topic
        let scan_cap = if scope.thread_id == Some(GENERAL_THREAD_ID) {
            (target_limit * 3).min(1000)
        } else {
            target_limit
        };
        let mut scanned = 0usize;

        while let Some(msg) = iter
            .next()
            .await
            .map_err(|e| Self::map_invocation_err("iter_messages", e))?
        {
            scanned += 1;
            let converted = convert_grammers_message(&msg);
            if let Some(min_id) = req.min_id {
                if converted.id <= min_id {
                    break;
                }
            }
            if let Some(since) = req.since_unix {
                if converted.date_unix < since {
                    break;
                }
            }
            if let Some(expected_thread) = scope.thread_id {
                if converted.thread_id != expected_thread {
                    if scanned >= scan_cap {
                        break;
                    }
                    continue;
                }
            }
            results.push(converted);
            if results.len() >= target_limit || scanned >= scan_cap {
                break;
            }
        }
        Ok(results)
    }

    async fn get_message_by_id(&self, chat_id: i64, msg_id: i32) -> Result<Option<TgMessage>> {
        let peer_ref = self.resolve_peer_ref(chat_id).await?;
        let msgs = self
            .client
            .get_messages_by_id(peer_ref, &[msg_id])
            .await
            .map_err(|e| Self::map_invocation_err("get_messages_by_id", e))?;
        Ok(msgs
            .into_iter()
            .flatten()
            .next()
            .map(|m| convert_grammers_message(&m)))
    }

    async fn search_messages(
        &self,
        scope: &ScriptScope,
        query: &str,
        limit: usize,
    ) -> Result<Vec<TgMessage>> {
        let peer_ref = self.resolve_peer_ref(scope.chat_id).await?;
        let target_limit = limit.clamp(1, 100);
        let mut iter = self
            .client
            .search_messages(peer_ref)
            .query(query)
            .limit(target_limit * 2);
        let mut out = Vec::new();
        while let Some(msg) = iter
            .next()
            .await
            .map_err(|e| Self::map_invocation_err("search_messages", e))?
        {
            let converted = convert_grammers_message(&msg);
            if let Some(expected_thread) = scope.thread_id {
                if converted.thread_id != expected_thread {
                    continue;
                }
            }
            out.push(converted);
            if out.len() >= target_limit {
                break;
            }
        }
        Ok(out)
    }

    async fn send_message(&self, scope: &ScriptScope, text: &str, opts: SendOpts) -> Result<i32> {
        self.write_limiter.check_and_record().await?;
        let peer_ref = self.resolve_peer_ref(scope.chat_id).await?;
        let branded = brand_bot_message(opts.script_label.as_deref(), text, opts.parse_mode.as_deref());

        let input = build_input_message(&branded, &opts);

        // If scoped to a named forum topic (thread_id > 0), send via raw SendMessage
        // with InputReplyToMessage { top_msg_id: Some(thread_id), ... } so it always lands in the topic.
        let msg_id = if let Some(thread_id) = scope.thread_id.filter(|&t| t > 0) {
            let reply_to_msg_id = opts.reply_to.unwrap_or(thread_id as i32);
            let reply_to = tl::enums::InputReplyTo::Message(tl::types::InputReplyToMessage {
                reply_to_msg_id,
                top_msg_id: Some(thread_id as i32),
                reply_to_peer_id: None,
                quote_text: None,
                quote_entities: None,
                quote_offset: None,
                monoforum_peer_id: None,
                todo_item_id: None,
                poll_option: None,
                quote_rich: None,
            });

            let (plain_text, entities) =
                parse_text_and_entities(&branded, opts.parse_mode.as_deref());
            let random_id = generate_random_id();
            let updates = self
                .client
                .invoke(&tl::functions::messages::SendMessage {
                    no_webpage: true,
                    silent: opts.silent,
                    background: false,
                    clear_draft: false,
                    peer: peer_ref.into(),
                    reply_to: Some(reply_to),
                    message: plain_text,
                    random_id,
                    reply_markup: None,
                    entities: if entities.is_empty() {
                        None
                    } else {
                        Some(entities)
                    },
                    schedule_date: None,
                    schedule_repeat_period: None,
                    send_as: None,
                    noforwards: false,
                    update_stickersets_order: false,
                    invert_media: false,
                    quick_reply_shortcut: None,
                    effect: None,
                    allow_paid_floodskip: false,
                    allow_paid_stars: None,
                    suggested_post: None,
                    rich_message: None,
                })
                .await
                .map_err(|e| Self::map_invocation_err("send_message_topic", e))?;

            extract_sent_msg_id(&updates)
        } else {
            let input = if let Some(reply_id) = opts.reply_to {
                input.reply_to(Some(reply_id))
            } else {
                input
            };
            let sent = self
                .client
                .send_message(peer_ref, input)
                .await
                .map_err(|e| Self::map_invocation_err("send_message", e))?;
            sent.id()
        };

        if msg_id > 0 {
            let _ = self
                .db
                .record_bot_sent_message(scope.chat_id, msg_id, opts.script_id)
                .await;
        }
        Ok(msg_id)
    }

    async fn edit_message(
        &self,
        scope: &ScriptScope,
        msg_id: i32,
        text: &str,
        opts: SendOpts,
    ) -> Result<()> {
        let allowed = self
            .db
            .is_bot_sent_message(scope.chat_id, msg_id, opts.script_id)
            .await
            .unwrap_or(false);
        if !allowed {
            bail!(
                "PermissionDenied: message #{msg_id} was not sent by tgfucina (cannot edit owner/other messages)"
            );
        }
        self.write_limiter.check_and_record().await?;
        let peer_ref = self.resolve_peer_ref(scope.chat_id).await?;
        let branded = brand_bot_message(opts.script_label.as_deref(), text, opts.parse_mode.as_deref());
        let input = build_input_message(&branded, &opts);
        self.client
            .edit_message(peer_ref, msg_id, input)
            .await
            .map_err(|e| Self::map_invocation_err("edit_message", e))?;
        Ok(())
    }

    async fn react(&self, scope: &ScriptScope, msg_id: i32) -> Result<()> {
        self.write_limiter.check_and_record().await?;
        let peer_ref = self.resolve_peer_ref(scope.chat_id).await?;
        self.client
            .send_reactions(peer_ref, msg_id, BOT_REACTION_EMOJI)
            .await
            .map_err(|e| Self::map_invocation_err("send_reactions", e))?;
        Ok(())
    }

    async fn send_saved_message(&self, text: &str) -> Result<i32> {
        let peer_ref = PeerRef {
            id: PeerId::self_user(),
            auth: PeerAuth::default(),
        };
        let branded = brand_bot_message(None, text, Some("html"));
        let input = InputMessage::new().html(&branded).link_preview(false);
        let sent = self
            .client
            .send_message(peer_ref, input)
            .await
            .map_err(|e| Self::map_invocation_err("send_saved_message", e))?;
        let id = sent.id();
        if let Ok(me) = self.self_user().await {
            let _ = self.db.record_bot_sent_message(me.id, id, None).await;
        }
        Ok(id)
    }
}

fn build_input_message(text: &str, opts: &SendOpts) -> InputMessage {
    let base = match opts.parse_mode.as_deref().map(|s| s.to_lowercase()).as_deref() {
        Some("plain") | Some("text") => InputMessage::new().text(text),
        _ => InputMessage::new().html(text),
    };
    base.silent(opts.silent).link_preview(false)
}

fn parse_text_and_entities(
    text: &str,
    parse_mode: Option<&str>,
) -> (String, Vec<tl::enums::MessageEntity>) {
    match parse_mode.map(|s| s.to_lowercase()).as_deref() {
        Some("plain") | Some("text") => (text.to_string(), Vec::new()),
        _ => grammers_client::parsers::parse_html_message(text),
    }
}

fn generate_random_id() -> i64 {
    use std::sync::atomic::{AtomicI64, Ordering};
    static COUNTER: AtomicI64 = AtomicI64::new(1);
    let nanos = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    nanos ^ (seq.wrapping_mul(0x517c_c1b7_2722_0a95u64 as i64))
}

fn extract_sent_msg_id(updates: &tl::enums::Updates) -> i32 {
    match updates {
        tl::enums::Updates::UpdateShortSentMessage(u) => u.id,
        tl::enums::Updates::Updates(u) => {
            for upd in &u.updates {
                match upd {
                    tl::enums::Update::MessageId(m) => return m.id,
                    tl::enums::Update::NewMessage(m) => return m.message.id(),
                    tl::enums::Update::NewChannelMessage(m) => return m.message.id(),
                    _ => {}
                }
            }
            0
        }
        _ => 0,
    }
}

fn unpack_tl_messages(
    res: tl::enums::messages::Messages,
) -> (
    Vec<tl::enums::Message>,
    Vec<tl::enums::User>,
    Vec<tl::enums::Chat>,
) {
    use tl::enums::messages::Messages;
    match res {
        Messages::Messages(m) => (m.messages, m.users, m.chats),
        Messages::Slice(m) => (m.messages, m.users, m.chats),
        Messages::ChannelMessages(m) => (m.messages, m.users, m.chats),
        Messages::NotModified(_) => (Vec::new(), Vec::new(), Vec::new()),
    }
}

fn build_user_lookup(users: &[tl::enums::User]) -> HashMap<i64, (String, Option<String>, bool)> {
    let mut map = HashMap::new();
    for u in users {
        if let tl::enums::User::User(user) = u {
            let name = match (&user.first_name, &user.last_name) {
                (Some(f), Some(l)) if !l.trim().is_empty() => format!("{f} {l}"),
                (Some(f), _) if !f.trim().is_empty() => f.clone(),
                _ => user
                    .username
                    .as_ref()
                    .map(|un| format!("@{un}"))
                    .unwrap_or_else(|| format!("User {}", user.id)),
            };
            map.insert(user.id, (name, user.username.clone(), user.bot));
        }
    }
    map
}

pub fn extract_thread_id_from_raw(raw: &tl::enums::Message) -> i64 {
    let reply_to = match raw {
        tl::enums::Message::Message(m) => m.reply_to.as_ref(),
        tl::enums::Message::Service(m) => m.reply_to.as_ref(),
        tl::enums::Message::Empty(_) => None,
    };
    match reply_to {
        Some(tl::enums::MessageReplyHeader::Header(h)) if h.forum_topic => {
            let id = h.reply_to_top_id.or(h.reply_to_msg_id).unwrap_or(0) as i64;
            if id <= 1 {
                GENERAL_THREAD_ID
            } else {
                id
            }
        }
        _ => GENERAL_THREAD_ID,
    }
}

pub fn extract_reply_to_msg_id(raw: &tl::enums::Message) -> Option<i32> {
    let reply_to = match raw {
        tl::enums::Message::Message(m) => m.reply_to.as_ref(),
        tl::enums::Message::Service(m) => m.reply_to.as_ref(),
        tl::enums::Message::Empty(_) => None,
    };
    match reply_to {
        Some(tl::enums::MessageReplyHeader::Header(h)) => h.reply_to_msg_id,
        _ => None,
    }
}

pub fn extract_reactions_from_raw(raw: &tl::enums::Message) -> Vec<TgReactionCount> {
    let tl::enums::Message::Message(m) = raw else {
        return Vec::new();
    };
    let Some(tl::enums::MessageReactions::Reactions(rx)) = &m.reactions else {
        return Vec::new();
    };
    rx.results
        .iter()
        .map(|rc| {
            let tl::enums::ReactionCount::Count(c) = rc;
            let emoji = match &c.reaction {
                tl::enums::Reaction::Emoji(e) => e.emoticon.clone(),
                tl::enums::Reaction::CustomEmoji(ce) => format!("custom:{}", ce.document_id),
                tl::enums::Reaction::Paid => "⭐".to_string(),
                tl::enums::Reaction::Empty => String::new(),
            };
            TgReactionCount {
                emoji,
                count: c.count,
            }
        })
        .filter(|r| !r.emoji.is_empty())
        .collect()
}

fn convert_raw_tl_message(
    chat_id: i64,
    raw: &tl::enums::Message,
    users: &HashMap<i64, (String, Option<String>, bool)>,
) -> Option<TgMessage> {
    let tl::enums::Message::Message(m) = raw else {
        return None;
    };
    let sender_id = m.from_id.as_ref().map(|p| match p {
        tl::enums::Peer::User(u) => u.user_id,
        tl::enums::Peer::Channel(c) => -(1000000000000 + c.channel_id),
        tl::enums::Peer::Chat(c) => -c.chat_id,
    });
    let (sender_name, sender_username, sender_is_bot) = sender_id
        .and_then(|id| users.get(&id).cloned())
        .unwrap_or_else(|| {
            (
                sender_id
                    .map(|id| format!("User {id}"))
                    .unwrap_or_else(|| "Unknown".to_string()),
                None,
                false,
            )
        });

    Some(TgMessage {
        id: m.id,
        chat_id,
        thread_id: extract_thread_id_from_raw(raw),
        sender_id,
        sender_name,
        sender_username,
        sender_is_bot,
        text: m.message.clone(),
        date_unix: m.date as i64,
        outgoing: m.out,
        reply_to_msg_id: extract_reply_to_msg_id(raw),
        reactions: extract_reactions_from_raw(raw),
    })
}

pub fn convert_grammers_message(msg: &grammers_client::message::Message) -> TgMessage {
    let chat_id = msg.peer_id().bot_api_dialog_id().unwrap_or(0);
    let sender_id = msg.sender_id().and_then(|p| p.bot_api_dialog_id());
    let (sender_name, sender_username, sender_is_bot) = match msg.sender() {
        Some(Peer::User(u)) => {
            let name = match (u.first_name(), u.last_name()) {
                (Some(f), Some(l)) if !l.trim().is_empty() => format!("{f} {l}"),
                (Some(f), _) if !f.trim().is_empty() => f.to_string(),
                _ => u
                    .username()
                    .map(|un| format!("@{un}"))
                    .unwrap_or_else(|| format!("User {}", sender_id.unwrap_or(0))),
            };
            (name, u.username().map(str::to_string), u.is_bot())
        }
        Some(other) => (
            other
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("Peer {}", sender_id.unwrap_or(0))),
            other.username().map(str::to_string),
            false,
        ),
        None => (
            sender_id
                .map(|id| format!("User {id}"))
                .unwrap_or_else(|| "Unknown".to_string()),
            None,
            false,
        ),
    };

    TgMessage {
        id: msg.id(),
        chat_id,
        thread_id: extract_thread_id_from_raw(&msg.raw),
        sender_id,
        sender_name,
        sender_username,
        sender_is_bot,
        text: msg.text().to_string(),
        date_unix: msg.date().as_second(),
        outgoing: msg.outgoing(),
        reply_to_msg_id: extract_reply_to_msg_id(&msg.raw),
        reactions: extract_reactions_from_raw(&msg.raw),
    }
}

// ── Mock Gateway for Deterministic Unit & Integration Tests ──────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedMockAction {
    pub kind: String,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub msg_id: Option<i32>,
    pub payload: String,
}

#[derive(Default)]
pub struct MockTgState {
    pub chats: Vec<TgChat>,
    pub topics: HashMap<i64, Vec<TgTopic>>,
    pub messages: Vec<TgMessage>,
    pub sent_actions: Vec<RecordedMockAction>,
    pub saved_messages: Vec<String>,
    pub next_msg_id: i32,
}

#[derive(Clone, Default)]
pub struct MockTgGateway {
    pub state: Arc<Mutex<MockTgState>>,
}

impl MockTgGateway {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(MockTgState {
                next_msg_id: 1000,
                ..Default::default()
            })),
        }
    }
}

#[async_trait]
impl TgGateway for MockTgGateway {
    async fn is_authorized(&self) -> Result<bool> {
        Ok(true)
    }

    async fn self_user(&self) -> Result<TgUser> {
        Ok(TgUser {
            id: 42,
            first_name: "Owner".into(),
            last_name: None,
            username: Some("owner".into()),
            is_bot: false,
        })
    }

    async fn list_dialogs(&self, limit: usize) -> Result<Vec<TgChat>> {
        let guard = self.state.lock().await;
        Ok(guard.chats.iter().take(limit).cloned().collect())
    }

    async fn list_forum_topics(&self, chat_id: i64, limit: usize) -> Result<Vec<TgTopic>> {
        let guard = self.state.lock().await;
        Ok(guard
            .topics
            .get(&chat_id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .take(limit)
            .collect())
    }

    async fn get_messages(
        &self,
        scope: &ScriptScope,
        req: HistoryQuery,
    ) -> Result<Vec<TgMessage>> {
        let guard = self.state.lock().await;
        let limit = req.limit.clamp(1, 500);
        let filtered = guard
            .messages
            .iter()
            .filter(|m| m.chat_id == scope.chat_id)
            .filter(|m| scope.thread_id.is_none_or(|t| m.thread_id == t))
            .filter(|m| req.min_id.is_none_or(|min| m.id > min))
            .filter(|m| req.offset_id.is_none_or(|off| m.id < off))
            .filter(|m| req.since_unix.is_none_or(|s| m.date_unix >= s))
            .take(limit)
            .cloned()
            .collect();
        Ok(filtered)
    }

    async fn get_message_by_id(&self, chat_id: i64, msg_id: i32) -> Result<Option<TgMessage>> {
        let guard = self.state.lock().await;
        Ok(guard
            .messages
            .iter()
            .find(|m| m.chat_id == chat_id && m.id == msg_id)
            .cloned())
    }

    async fn search_messages(
        &self,
        scope: &ScriptScope,
        query: &str,
        limit: usize,
    ) -> Result<Vec<TgMessage>> {
        let q = query.to_lowercase();
        let guard = self.state.lock().await;
        Ok(guard
            .messages
            .iter()
            .filter(|m| m.chat_id == scope.chat_id)
            .filter(|m| scope.thread_id.is_none_or(|t| m.thread_id == t))
            .filter(|m| m.text.to_lowercase().contains(&q))
            .take(limit.clamp(1, 100))
            .cloned()
            .collect())
    }

    async fn send_message(&self, scope: &ScriptScope, text: &str, opts: SendOpts) -> Result<i32> {
        let mut guard = self.state.lock().await;
        guard.next_msg_id += 1;
        let id = guard.next_msg_id;
        let branded = brand_bot_message(opts.script_label.as_deref(), text, opts.parse_mode.as_deref());
        guard.sent_actions.push(RecordedMockAction {
            kind: "send_message".into(),
            chat_id: scope.chat_id,
            thread_id: scope.thread_id,
            msg_id: Some(id),
            payload: branded,
        });
        Ok(id)
    }

    async fn edit_message(
        &self,
        scope: &ScriptScope,
        msg_id: i32,
        text: &str,
        opts: SendOpts,
    ) -> Result<()> {
        let mut guard = self.state.lock().await;
        let was_sent_by_bot = guard.sent_actions.iter().any(|a| {
            a.kind == "send_message" && a.chat_id == scope.chat_id && a.msg_id == Some(msg_id)
        });
        if !was_sent_by_bot {
            bail!(
                "PermissionDenied: message #{msg_id} was not sent by tgfucina (cannot edit owner/other messages)"
            );
        }
        let branded = brand_bot_message(opts.script_label.as_deref(), text, opts.parse_mode.as_deref());
        guard.sent_actions.push(RecordedMockAction {
            kind: "edit_message".into(),
            chat_id: scope.chat_id,
            thread_id: scope.thread_id,
            msg_id: Some(msg_id),
            payload: branded,
        });
        Ok(())
    }

    async fn react(&self, scope: &ScriptScope, msg_id: i32) -> Result<()> {
        let mut guard = self.state.lock().await;
        guard.sent_actions.push(RecordedMockAction {
            kind: "react".into(),
            chat_id: scope.chat_id,
            thread_id: scope.thread_id,
            msg_id: Some(msg_id),
            payload: BOT_REACTION_EMOJI.to_string(),
        });
        Ok(())
    }

    async fn send_saved_message(&self, text: &str) -> Result<i32> {
        let mut guard = self.state.lock().await;
        guard.next_msg_id += 1;
        let id = guard.next_msg_id;
        let branded = brand_bot_message(None, text, Some("html"));
        guard.saved_messages.push(branded);
        Ok(id)
    }
}
