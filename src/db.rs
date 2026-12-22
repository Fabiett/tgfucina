use anyhow::{bail, Context, Result};
use chrono::{Duration, Utc};
use serde::{Deserialize, Serialize};
use sqlx::{
    sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous},
    FromRow, SqlitePool,
};
use std::str::FromStr;

pub const KV_MAX_KEYS_PER_SCRIPT: i64 = 1000;
pub const KV_MAX_VALUE_BYTES: usize = 64 * 1024;
pub const ERROR_LOGS_MAX_ROWS: i64 = 2000;
pub const BUILD_TRACES_MAX_ROWS: i64 = 1000;

#[derive(Clone)]
pub struct Db {
    pool: SqlitePool,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct KnownChatRow {
    pub chat_id: i64,
    pub access_hash: Option<i64>,
    pub chat_type: String,
    pub title: String,
    pub username: Option<String>,
    pub is_forum: i64,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct KnownTopicRow {
    pub chat_id: i64,
    pub thread_id: i64,
    pub title: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ScriptRow {
    pub id: i64,
    pub name: String,
    pub description: String,
    pub prompt: String,
    pub code: String,
    pub version: i64,
    pub status: String,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub trigger_kind: String,
    pub cron_expr: Option<String>,
    pub match_regex: Option<String>,
    pub capabilities_json: String,
    pub max_writes_per_run: i64,
    pub consecutive_errors: i64,
    pub last_run_at: Option<String>,
    pub next_run_at: Option<String>,
    #[serde(default = "default_runner_str")]
    pub runner: String,
    #[serde(default)]
    pub shadow_mode: i64,
    #[serde(default)]
    pub active_confirmed_at: Option<String>,
    #[serde(default = "default_rate_limit_per_hour")]
    pub rate_limit_per_hour: i64,
    #[serde(default = "default_cooldown_secs")]
    pub cooldown_secs: i64,
    pub created_at: String,
    pub updated_at: String,
}

fn default_runner_str() -> String {
    "userbot:silent".to_string()
}

fn default_rate_limit_per_hour() -> i64 {
    30
}

fn default_cooldown_secs() -> i64 {
    5
}

impl ScriptRow {
    pub fn capabilities(&self) -> Vec<String> {
        serde_json::from_str(&self.capabilities_json).unwrap_or_default()
    }

    pub fn has_capability(&self, cap: &str) -> bool {
        self.capabilities()
            .iter()
            .any(|c| c.eq_ignore_ascii_case(cap))
    }

    pub fn is_shadow(&self) -> bool {
        self.shadow_mode != 0
    }

    pub fn worker_alias(&self) -> Option<&str> {
        self.runner.strip_prefix("bot:")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ScriptScopeRow {
    pub id: i64,
    pub script_id: i64,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ScriptRevisionRow {
    pub id: i64,
    pub script_id: i64,
    pub version: i64,
    pub prompt: String,
    pub code: String,
    pub capabilities_json: String,
    pub change_summary: String,
    pub change_source: String,
    pub test_report_json: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ProposalRow {
    pub id: i64,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub reply_to_msg_id: Option<i64>,
    pub reply_context_json: Option<String>,
    pub bot_msg_id: Option<i64>,
    pub status: String,
    pub prompt_history_json: String,
    pub proposal_markdown: String,
    pub proposed_spec_json: Option<String>,
    pub script_id: Option<i64>,
    pub pending_context_json: Option<String>,
    pub context_consent_status: String,
    #[serde(default = "default_runner_str")]
    pub target_runner: String,
    #[serde(default)]
    pub origin_msg_id: Option<i64>,
    #[serde(default)]
    pub sanitized_context_json: Option<String>,
    #[serde(default)]
    pub control_topic_id: Option<i64>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct WorkerBotRow {
    pub id: i64,
    pub alias: String,
    #[serde(skip_serializing)]
    pub token: String,
    pub bot_user_id: Option<i64>,
    pub username: Option<String>,
    pub display_name: Option<String>,
    pub enabled: i64,
    pub status: String,
    pub last_error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ControlBotTopicRow {
    pub topic_key: String,
    pub thread_id: i64,
    pub title: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ShadowOutputRow {
    pub id: i64,
    pub script_id: i64,
    pub run_id: Option<i64>,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub action_kind: String,
    pub payload_json: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct PendingConfirmationRow {
    pub id: i64,
    pub kind: String,
    pub script_id: i64,
    pub payload_json: String,
    pub control_msg_id: Option<i64>,
    pub status: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone)]
pub struct NewProposal {
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub reply_to_msg_id: Option<i64>,
    pub reply_context_json: Option<String>,
    pub prompt_history_json: String,
    pub proposal_markdown: String,
    pub proposed_spec_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct FixProposalRow {
    pub id: i64,
    pub script_id: i64,
    pub run_id: Option<i64>,
    pub from_version: i64,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub bot_msg_id: Option<i64>,
    pub status: String,
    pub error_summary: String,
    pub diagnosis_text: String,
    pub fix_summary: String,
    pub proposed_code: String,
    pub proposed_capabilities_json: String,
    pub steering_history_json: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone)]
pub struct NewFixProposal {
    pub script_id: i64,
    pub run_id: Option<i64>,
    pub from_version: i64,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub error_summary: String,
    pub diagnosis_text: String,
    pub fix_summary: String,
    pub proposed_code: String,
    pub proposed_capabilities: Vec<String>,
    pub steering_history_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ScriptRunRow {
    pub id: i64,
    pub script_id: i64,
    pub trigger_source: String,
    pub dry_run: i64,
    pub status: String,
    pub duration_ms: i64,
    pub logs_text: String,
    pub actions_json: String,
    pub llm_calls: i64,
    pub llm_tokens: i64,
    pub error_message: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct ScriptKvRow {
    pub script_id: i64,
    pub key: String,
    pub value_json: String,
    pub updated_at: String,
}

#[derive(Debug, Clone)]
pub struct NewScript {
    pub name: String,
    pub description: String,
    pub prompt: String,
    pub code: String,
    pub chat_id: i64,
    pub thread_id: Option<i64>,
    pub trigger_kind: String,
    pub cron_expr: Option<String>,
    pub match_regex: Option<String>,
    pub capabilities: Vec<String>,
    pub max_writes_per_run: i64,
}

#[derive(Debug, Clone)]
pub struct ScriptUpdate {
    pub name: String,
    pub description: String,
    pub prompt: String,
    pub code: String,
    pub trigger_kind: String,
    pub cron_expr: Option<String>,
    pub match_regex: Option<String>,
    pub capabilities: Vec<String>,
    pub max_writes_per_run: i64,
}

#[derive(Debug, Clone)]
pub struct NewScriptRun {
    pub script_id: i64,
    pub trigger_source: String,
    pub dry_run: bool,
    pub status: String,
    pub duration_ms: i64,
    pub logs_text: String,
    pub actions_json: String,
    pub llm_calls: i64,
    pub llm_tokens: i64,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone)]
pub struct NewLlmUsage {
    pub purpose: String,
    pub script_id: Option<i64>,
    pub provider: String,
    pub model: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub total_tokens: i64,
    pub latency_ms: i64,
    pub status: String,
    pub error_code: Option<String>,
}

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct LlmUsageSummary {
    pub requests_24h: i64,
    pub total_tokens_24h: i64,
    pub script_llm_calls_24h: i64,
    pub script_llm_tokens_24h: i64,
    pub total_tokens_all: i64,
}

#[derive(Debug, Clone)]
pub struct NewErrorLog {
    pub level: String,
    pub source: String,
    pub error_code: Option<String>,
    pub script_id: Option<i64>,
    pub chat_id: Option<i64>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, FromRow)]
pub struct ErrorLogRow {
    pub id: i64,
    pub level: String,
    pub source: String,
    pub error_code: Option<String>,
    pub script_id: Option<i64>,
    pub chat_id: Option<i64>,
    pub message: String,
    pub created_at: String,
}

#[derive(Debug, Clone)]
pub struct NewBuildTrace {
    pub entity_kind: String,
    pub entity_id: Option<i64>,
    pub stage: String,
    pub status: String,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub duration_ms: i64,
    pub tokens: i64,
    pub reasoning_text: String,
    pub log_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct BuildTraceRow {
    pub id: i64,
    pub entity_kind: String,
    pub entity_id: Option<i64>,
    pub stage: String,
    pub status: String,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub duration_ms: i64,
    pub tokens: i64,
    pub reasoning_text: String,
    pub log_text: String,
    pub created_at: String,
}

impl Db {
    pub async fn connect(database_url: &str) -> Result<Self> {
        let options = SqliteConnectOptions::from_str(database_url)
            .with_context(|| format!("Invalid SQLite DATABASE_URL: {database_url}"))?
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .synchronous(SqliteSynchronous::Normal)
            .foreign_keys(true)
            .busy_timeout(std::time::Duration::from_secs(5));

        let pool = SqlitePoolOptions::new()
            .max_connections(5)
            .connect_with(options)
            .await
            .context("Failed to connect to SQLite database")?;

        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .context("Failed to run SQLite migrations")?;

        Ok(Self { pool })
    }

    pub async fn health_check(&self) -> Result<()> {
        sqlx::query("SELECT 1").execute(&self.pool).await?;
        Ok(())
    }

    // ── Known Chats & Topics ─────────────────────────────────────────────

    pub async fn upsert_chat(
        &self,
        chat_id: i64,
        access_hash: Option<i64>,
        chat_type: &str,
        title: &str,
        username: Option<&str>,
        is_forum: bool,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT INTO known_chats (chat_id, access_hash, chat_type, title, username, is_forum, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(chat_id) DO UPDATE SET
                access_hash = COALESCE(excluded.access_hash, known_chats.access_hash),
                chat_type = excluded.chat_type,
                title = excluded.title,
                username = excluded.username,
                is_forum = excluded.is_forum,
                updated_at = excluded.updated_at
            "#,
        )
        .bind(chat_id)
        .bind(access_hash)
        .bind(chat_type)
        .bind(title)
        .bind(username)
        .bind(if is_forum { 1i64 } else { 0i64 })
        .bind(&now)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn list_chats(&self) -> Result<Vec<KnownChatRow>> {
        let rows = sqlx::query_as::<_, KnownChatRow>(
            "SELECT chat_id, access_hash, chat_type, title, username, is_forum, updated_at
             FROM known_chats ORDER BY title COLLATE NOCASE ASC",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn get_chat(&self, chat_id: i64) -> Result<Option<KnownChatRow>> {
        let row = sqlx::query_as::<_, KnownChatRow>(
            "SELECT chat_id, access_hash, chat_type, title, username, is_forum, updated_at
             FROM known_chats WHERE chat_id = ?1",
        )
        .bind(chat_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn upsert_topic(&self, chat_id: i64, thread_id: i64, title: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT INTO known_topics (chat_id, thread_id, title, updated_at)
            VALUES (?1, ?2, ?3, ?4)
            ON CONFLICT(chat_id, thread_id) DO UPDATE SET
                title = excluded.title,
                updated_at = excluded.updated_at
            "#,
        )
        .bind(chat_id)
        .bind(thread_id)
        .bind(title)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn list_topics(&self, chat_id: i64) -> Result<Vec<KnownTopicRow>> {
        let rows = sqlx::query_as::<_, KnownTopicRow>(
            "SELECT chat_id, thread_id, title, updated_at
             FROM known_topics WHERE chat_id = ?1 ORDER BY thread_id ASC",
        )
        .bind(chat_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn get_topic(&self, chat_id: i64, thread_id: i64) -> Result<Option<KnownTopicRow>> {
        let row = sqlx::query_as::<_, KnownTopicRow>(
            "SELECT chat_id, thread_id, title, updated_at
             FROM known_topics WHERE chat_id = ?1 AND thread_id = ?2",
        )
        .bind(chat_id)
        .bind(thread_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    // ── Scripts & Revisions ──────────────────────────────────────────────

    pub async fn create_script(&self, new: &NewScript) -> Result<ScriptRow> {
        let now = Utc::now().to_rfc3339();
        let caps_json = serde_json::to_string(&new.capabilities)?;
        let initial_runner = if new.capabilities.iter().any(|c| {
            c.eq_ignore_ascii_case("send_message") || c.eq_ignore_ascii_case("react")
        }) {
            "userbot:active"
        } else {
            "userbot:silent"
        };
        let res = sqlx::query(
            r#"
            INSERT INTO scripts (
                name, description, prompt, code, version, status,
                chat_id, thread_id, trigger_kind, cron_expr, match_regex,
                capabilities_json, max_writes_per_run, consecutive_errors,
                runner, shadow_mode,
                created_at, updated_at
            ) VALUES (
                ?1, ?2, ?3, ?4, 1, 'draft',
                ?5, ?6, ?7, ?8, ?9,
                ?10, ?11, 0,
                ?12, 0,
                ?13, ?13
            )
            "#,
        )
        .bind(&new.name)
        .bind(&new.description)
        .bind(&new.prompt)
        .bind(&new.code)
        .bind(new.chat_id)
        .bind(new.thread_id)
        .bind(&new.trigger_kind)
        .bind(&new.cron_expr)
        .bind(&new.match_regex)
        .bind(&caps_json)
        .bind(new.max_writes_per_run)
        .bind(initial_runner)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        let id = res.last_insert_rowid();

        sqlx::query(
            r#"
            INSERT INTO script_revisions (
                script_id, version, prompt, code, capabilities_json,
                change_summary, change_source, test_report_json, created_at
            )
            VALUES (?1, 1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
        )
        .bind(id)
        .bind(&new.prompt)
        .bind(&new.code)
        .bind(&caps_json)
        .bind("Initial implementation")
        .bind("initial")
        .bind(None::<String>)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        // Register the script's initial/origin scope in script_scopes
        sqlx::query(
            r#"
            INSERT OR IGNORE INTO script_scopes (script_id, chat_id, thread_id, created_at)
            VALUES (?1, ?2, ?3, ?4)
            "#,
        )
        .bind(id)
        .bind(new.chat_id)
        .bind(new.thread_id)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        self.get_script(id)
            .await?
            .context("Newly inserted script missing")
    }

    pub async fn get_script(&self, id: i64) -> Result<Option<ScriptRow>> {
        let row = sqlx::query_as::<_, ScriptRow>(
            "SELECT * FROM scripts WHERE id = ?1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn list_scripts(&self) -> Result<Vec<ScriptRow>> {
        let rows = sqlx::query_as::<_, ScriptRow>(
            "SELECT * FROM scripts ORDER BY updated_at DESC, id DESC",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn list_active_scripts_for_scope(
        &self,
        chat_id: i64,
        thread_id: i64,
    ) -> Result<Vec<ScriptRow>> {
        let rows = sqlx::query_as::<_, ScriptRow>(
            r#"
            SELECT DISTINCT s.*
            FROM scripts s
            INNER JOIN script_scopes sc ON sc.script_id = s.id
            WHERE s.status = 'active'
              AND sc.chat_id = ?1
              AND (sc.thread_id IS NULL OR sc.thread_id = ?2)
              AND s.trigger_kind IN ('on_message', 'hybrid')
            ORDER BY s.id ASC
            "#,
        )
        .bind(chat_id)
        .bind(thread_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn list_script_scopes(&self, script_id: i64) -> Result<Vec<ScriptScopeRow>> {
        let rows = sqlx::query_as::<_, ScriptScopeRow>(
            "SELECT * FROM script_scopes WHERE script_id = ?1 ORDER BY id ASC",
        )
        .bind(script_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn list_scripts_for_scope(
        &self,
        chat_id: i64,
        thread_id: Option<i64>,
    ) -> Result<Vec<ScriptRow>> {
        let rows = sqlx::query_as::<_, ScriptRow>(
            r#"
            SELECT DISTINCT s.*
            FROM scripts s
            INNER JOIN script_scopes sc ON sc.script_id = s.id
            WHERE sc.chat_id = ?1
              AND (sc.thread_id IS NULL OR (?2 IS NOT NULL AND sc.thread_id = ?2))
            ORDER BY s.updated_at DESC, s.id DESC
            "#,
        )
        .bind(chat_id)
        .bind(thread_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn add_script_scope(
        &self,
        script_id: i64,
        chat_id: i64,
        thread_id: Option<i64>,
    ) -> Result<ScriptScopeRow> {
        let _ = self
            .get_script(script_id)
            .await?
            .with_context(|| format!("Script #{script_id} not found"))?;
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT OR IGNORE INTO script_scopes (script_id, chat_id, thread_id, created_at)
            VALUES (?1, ?2, ?3, ?4)
            "#,
        )
        .bind(script_id)
        .bind(chat_id)
        .bind(thread_id)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        let row = sqlx::query_as::<_, ScriptScopeRow>(
            r#"
            SELECT * FROM script_scopes
            WHERE script_id = ?1
              AND chat_id = ?2
              AND COALESCE(thread_id, -1) = COALESCE(?3, -1)
            LIMIT 1
            "#,
        )
        .bind(script_id)
        .bind(chat_id)
        .bind(thread_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn remove_script_scope(&self, script_id: i64, scope_id: i64) -> Result<bool> {
        let scopes = self.list_script_scopes(script_id).await?;
        if scopes.len() <= 1 {
            bail!("Cannot detach the last remaining scope of script #{script_id}; delete or pause the script instead");
        }
        let res = sqlx::query("DELETE FROM script_scopes WHERE id = ?1 AND script_id = ?2")
            .bind(scope_id)
            .bind(script_id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
    }

    pub async fn remove_script_scope_by_target(
        &self,
        script_id: i64,
        chat_id: i64,
        thread_id: Option<i64>,
    ) -> Result<bool> {
        let scopes = self.list_script_scopes(script_id).await?;
        if scopes.len() <= 1 {
            bail!("Cannot detach the last remaining scope of script #{script_id}; delete or pause the script instead");
        }
        let res = sqlx::query(
            r#"
            DELETE FROM script_scopes
            WHERE script_id = ?1
              AND chat_id = ?2
              AND COALESCE(thread_id, -1) = COALESCE(?3, -1)
            "#,
        )
        .bind(script_id)
        .bind(chat_id)
        .bind(thread_id)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    pub async fn list_due_cron_scripts(&self, now_rfc3339: &str) -> Result<Vec<ScriptRow>> {
        let rows = sqlx::query_as::<_, ScriptRow>(
            r#"
            SELECT * FROM scripts
            WHERE status = 'active'
              AND trigger_kind IN ('cron', 'hybrid')
              AND cron_expr IS NOT NULL
              AND (next_run_at IS NULL OR next_run_at <= ?1)
            ORDER BY next_run_at ASC, id ASC
            "#,
        )
        .bind(now_rfc3339)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    /// Updates a script's code/metadata, increments version, stores a revision,
    /// and ALWAYS returns status to `draft` so explicit approval is required before execution.
    pub async fn revise_script(&self, id: i64, upd: &ScriptUpdate) -> Result<ScriptRow> {
        self.revise_script_with_meta(id, upd, "Revised script", "revise", None, false)
            .await
    }

    /// Updates a script with full revision metadata (`change_summary`, `change_source`, `test_report_json`).
    /// When `preserve_active` is true (e.g. user explicitly accepted a tested error fix), an `active`
    /// script stays `active` (or an `errored` script resumes `active`) and resets `consecutive_errors`.
    pub async fn revise_script_with_meta(
        &self,
        id: i64,
        upd: &ScriptUpdate,
        change_summary: &str,
        change_source: &str,
        test_report_json: Option<&str>,
        preserve_active: bool,
    ) -> Result<ScriptRow> {
        let existing = self
            .get_script(id)
            .await?
            .with_context(|| format!("Script #{id} not found"))?;
        let new_version = existing.version + 1;
        let now = Utc::now().to_rfc3339();
        let caps_json = serde_json::to_string(&upd.capabilities)?;
        let next_status = if preserve_active
            && matches!(existing.status.as_str(), "active" | "errored")
        {
            "active"
        } else {
            "draft"
        };

        sqlx::query(
            r#"
            UPDATE scripts SET
                name = ?1,
                description = ?2,
                prompt = ?3,
                code = ?4,
                version = ?5,
                status = ?6,
                trigger_kind = ?7,
                cron_expr = ?8,
                match_regex = ?9,
                capabilities_json = ?10,
                max_writes_per_run = ?11,
                consecutive_errors = 0,
                next_run_at = CASE WHEN ?6 = 'active' THEN next_run_at ELSE NULL END,
                updated_at = ?12
            WHERE id = ?13
            "#,
        )
        .bind(&upd.name)
        .bind(&upd.description)
        .bind(&upd.prompt)
        .bind(&upd.code)
        .bind(new_version)
        .bind(next_status)
        .bind(&upd.trigger_kind)
        .bind(&upd.cron_expr)
        .bind(&upd.match_regex)
        .bind(&caps_json)
        .bind(upd.max_writes_per_run)
        .bind(&now)
        .bind(id)
        .execute(&self.pool)
        .await?;

        sqlx::query(
            r#"
            INSERT INTO script_revisions (
                script_id, version, prompt, code, capabilities_json,
                change_summary, change_source, test_report_json, created_at
            )
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            "#,
        )
        .bind(id)
        .bind(new_version)
        .bind(&upd.prompt)
        .bind(&upd.code)
        .bind(&caps_json)
        .bind(change_summary)
        .bind(change_source)
        .bind(test_report_json)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        self.get_script(id)
            .await?
            .context("Updated script missing")
    }

    pub async fn update_latest_revision_report(
        &self,
        script_id: i64,
        version: i64,
        change_summary: &str,
        change_source: &str,
        test_report_json: Option<&str>,
    ) -> Result<()> {
        sqlx::query(
            r#"
            UPDATE script_revisions
            SET change_summary = ?1, change_source = ?2, test_report_json = ?3
            WHERE script_id = ?4 AND version = ?5
            "#,
        )
        .bind(change_summary)
        .bind(change_source)
        .bind(test_report_json)
        .bind(script_id)
        .bind(version)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn list_script_revisions(&self, script_id: i64) -> Result<Vec<ScriptRevisionRow>> {
        let rows = sqlx::query_as::<_, ScriptRevisionRow>(
            "SELECT * FROM script_revisions WHERE script_id = ?1 ORDER BY version DESC",
        )
        .bind(script_id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn get_script_revision(
        &self,
        script_id: i64,
        version: i64,
    ) -> Result<Option<ScriptRevisionRow>> {
        let row = sqlx::query_as::<_, ScriptRevisionRow>(
            "SELECT * FROM script_revisions WHERE script_id = ?1 AND version = ?2",
        )
        .bind(script_id)
        .bind(version)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    /// Rolls a script back to an earlier saved revision by creating a new version snapshot.
    pub async fn rollback_script_to_version(
        &self,
        script_id: i64,
        target_version: i64,
    ) -> Result<ScriptRow> {
        let existing = self
            .get_script(script_id)
            .await?
            .with_context(|| format!("Script #{script_id} not found"))?;
        let rev = self
            .get_script_revision(script_id, target_version)
            .await?
            .with_context(|| {
                format!("Revision v{target_version} for script #{script_id} not found")
            })?;
        let caps: Vec<String> = serde_json::from_str(&rev.capabilities_json).unwrap_or_default();
        self.revise_script_with_meta(
            script_id,
            &ScriptUpdate {
                name: existing.name,
                description: existing.description,
                prompt: rev.prompt,
                code: rev.code,
                trigger_kind: existing.trigger_kind,
                cron_expr: existing.cron_expr,
                match_regex: existing.match_regex,
                capabilities: caps,
                max_writes_per_run: existing.max_writes_per_run,
            },
            &format!("Rolled back to v{target_version}"),
            "rollback",
            None,
            false,
        )
        .await
    }

    pub async fn approve_script(&self, id: i64, next_run_at: Option<&str>) -> Result<ScriptRow> {
        let now = Utc::now().to_rfc3339();
        let res = sqlx::query(
            r#"
            UPDATE scripts SET
                status = 'active',
                consecutive_errors = 0,
                next_run_at = ?1,
                updated_at = ?2
            WHERE id = ?3
            "#,
        )
        .bind(next_run_at)
        .bind(&now)
        .bind(id)
        .execute(&self.pool)
        .await?;
        if res.rows_affected() == 0 {
            bail!("Script #{id} not found");
        }
        self.get_script(id)
            .await?
            .context("Approved script missing")
    }

    pub async fn set_script_status(&self, id: i64, status: &str) -> Result<ScriptRow> {
        let now = Utc::now().to_rfc3339();
        let res = sqlx::query(
            "UPDATE scripts SET status = ?1, updated_at = ?2 WHERE id = ?3",
        )
        .bind(status)
        .bind(&now)
        .bind(id)
        .execute(&self.pool)
        .await?;
        if res.rows_affected() == 0 {
            bail!("Script #{id} not found");
        }
        self.get_script(id)
            .await?
            .context("Updated script missing")
    }

    pub async fn delete_script(&self, id: i64) -> Result<bool> {
        let res = sqlx::query("DELETE FROM scripts WHERE id = ?1")
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
    }

    // ── Script Runs ──────────────────────────────────────────────────────

    pub async fn record_script_run(&self, run: &NewScriptRun) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        let res = sqlx::query(
            r#"
            INSERT INTO script_runs (
                script_id, trigger_source, dry_run, status, duration_ms,
                logs_text, actions_json, llm_calls, llm_tokens, error_message, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            "#,
        )
        .bind(run.script_id)
        .bind(&run.trigger_source)
        .bind(if run.dry_run { 1i64 } else { 0i64 })
        .bind(&run.status)
        .bind(run.duration_ms)
        .bind(&run.logs_text)
        .bind(&run.actions_json)
        .bind(run.llm_calls)
        .bind(run.llm_tokens)
        .bind(&run.error_message)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        Ok(res.last_insert_rowid())
    }

    /// Updates `last_run_at`, `next_run_at`, and `consecutive_errors` after a non-dry run.
    /// Returns the updated `consecutive_errors` count.
    pub async fn update_script_after_run(
        &self,
        script_id: i64,
        succeeded: bool,
        next_run_at: Option<&str>,
    ) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        if succeeded {
            sqlx::query(
                r#"
                UPDATE scripts SET
                    consecutive_errors = 0,
                    last_run_at = ?1,
                    next_run_at = COALESCE(?2, next_run_at),
                    updated_at = ?1
                WHERE id = ?3
                "#,
            )
            .bind(&now)
            .bind(next_run_at)
            .bind(script_id)
            .execute(&self.pool)
            .await?;
            Ok(0)
        } else {
            sqlx::query(
                r#"
                UPDATE scripts SET
                    consecutive_errors = consecutive_errors + 1,
                    last_run_at = ?1,
                    next_run_at = COALESCE(?2, next_run_at),
                    updated_at = ?1
                WHERE id = ?3
                "#,
            )
            .bind(&now)
            .bind(next_run_at)
            .bind(script_id)
            .execute(&self.pool)
            .await?;
            let count: i64 = sqlx::query_scalar(
                "SELECT consecutive_errors FROM scripts WHERE id = ?1",
            )
            .bind(script_id)
            .fetch_one(&self.pool)
            .await?;
            Ok(count)
        }
    }

    pub async fn list_script_runs(
        &self,
        script_id: i64,
        limit: i64,
    ) -> Result<Vec<ScriptRunRow>> {
        let rows = sqlx::query_as::<_, ScriptRunRow>(
            "SELECT * FROM script_runs WHERE script_id = ?1 ORDER BY id DESC LIMIT ?2",
        )
        .bind(script_id)
        .bind(limit.clamp(1, 200))
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    // ── Per-Script KV Store ──────────────────────────────────────────────

    pub async fn kv_get(&self, script_id: i64, key: &str) -> Result<Option<String>> {
        let val: Option<String> = sqlx::query_scalar(
            "SELECT value_json FROM script_kv WHERE script_id = ?1 AND key = ?2",
        )
        .bind(script_id)
        .bind(key)
        .fetch_optional(&self.pool)
        .await?;
        Ok(val)
    }

    pub async fn kv_set(&self, script_id: i64, key: &str, value_json: &str) -> Result<()> {
        if key.is_empty() || key.len() > 256 {
            bail!("KV key must be 1..=256 bytes");
        }
        if value_json.len() > KV_MAX_VALUE_BYTES {
            bail!(
                "KV value exceeds max size ({} bytes > {} bytes)",
                value_json.len(),
                KV_MAX_VALUE_BYTES
            );
        }

        let exists: Option<i64> = sqlx::query_scalar(
            "SELECT 1 FROM script_kv WHERE script_id = ?1 AND key = ?2",
        )
        .bind(script_id)
        .bind(key)
        .fetch_optional(&self.pool)
        .await?;

        if exists.is_none() {
            let count: i64 = sqlx::query_scalar(
                "SELECT COUNT(*) FROM script_kv WHERE script_id = ?1",
            )
            .bind(script_id)
            .fetch_one(&self.pool)
            .await?;
            if count >= KV_MAX_KEYS_PER_SCRIPT {
                bail!("KV key quota exceeded (max {KV_MAX_KEYS_PER_SCRIPT} keys per script)");
            }
        }

        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT INTO script_kv (script_id, key, value_json, updated_at)
            VALUES (?1, ?2, ?3, ?4)
            ON CONFLICT(script_id, key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
            "#,
        )
        .bind(script_id)
        .bind(key)
        .bind(value_json)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn kv_delete(&self, script_id: i64, key: &str) -> Result<bool> {
        let res = sqlx::query("DELETE FROM script_kv WHERE script_id = ?1 AND key = ?2")
            .bind(script_id)
            .bind(key)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
    }

    pub async fn kv_list(&self, script_id: i64, prefix: Option<&str>) -> Result<Vec<ScriptKvRow>> {
        let rows = if let Some(p) = prefix.filter(|s| !s.is_empty()) {
            let pattern = format!("{p}%");
            sqlx::query_as::<_, ScriptKvRow>(
                "SELECT script_id, key, value_json, updated_at
                 FROM script_kv WHERE script_id = ?1 AND key LIKE ?2
                 ORDER BY key ASC LIMIT 500",
            )
            .bind(script_id)
            .bind(pattern)
            .fetch_all(&self.pool)
            .await?
        } else {
            sqlx::query_as::<_, ScriptKvRow>(
                "SELECT script_id, key, value_json, updated_at
                 FROM script_kv WHERE script_id = ?1
                 ORDER BY key ASC LIMIT 500",
            )
            .bind(script_id)
            .fetch_all(&self.pool)
            .await?
        };
        Ok(rows)
    }

    pub async fn kv_incr(&self, script_id: i64, key: &str, delta: f64) -> Result<f64> {
        let current = self
            .kv_get(script_id, key)
            .await?
            .and_then(|s| serde_json::from_str::<f64>(&s).ok())
            .unwrap_or(0.0);
        let next = current + delta;
        self.kv_set(script_id, key, &serde_json::to_string(&next)?)
            .await?;
        Ok(next)
    }

    // ── LLM Usage & Telemetry ────────────────────────────────────────────

    pub async fn record_llm_usage(&self, rec: &NewLlmUsage) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT INTO llm_usage (
                purpose, script_id, provider, model, prompt_tokens,
                completion_tokens, total_tokens, latency_ms, status, error_code, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            "#,
        )
        .bind(&rec.purpose)
        .bind(rec.script_id)
        .bind(&rec.provider)
        .bind(&rec.model)
        .bind(rec.prompt_tokens)
        .bind(rec.completion_tokens)
        .bind(rec.total_tokens)
        .bind(rec.latency_ms)
        .bind(&rec.status)
        .bind(&rec.error_code)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn count_script_llm_calls_24h(&self, script_id: i64) -> Result<i64> {
        let cutoff = (Utc::now() - Duration::hours(24)).to_rfc3339();
        let count: i64 = sqlx::query_scalar(
            r#"
            SELECT COUNT(*) FROM llm_usage
            WHERE script_id = ?1 AND purpose = 'script_llm_call' AND created_at >= ?2
            "#,
        )
        .bind(script_id)
        .bind(&cutoff)
        .fetch_one(&self.pool)
        .await?;
        Ok(count)
    }

    pub async fn llm_usage_summary(&self) -> Result<LlmUsageSummary> {
        let cutoff = (Utc::now() - Duration::hours(24)).to_rfc3339();
        let row = sqlx::query_as::<_, LlmUsageSummary>(
            r#"
            SELECT
                COALESCE(SUM(CASE WHEN created_at >= ?1 THEN 1 ELSE 0 END), 0) AS requests_24h,
                COALESCE(SUM(CASE WHEN created_at >= ?1 THEN total_tokens ELSE 0 END), 0) AS total_tokens_24h,
                COALESCE(SUM(CASE WHEN created_at >= ?1 AND purpose = 'script_llm_call' THEN 1 ELSE 0 END), 0) AS script_llm_calls_24h,
                COALESCE(SUM(CASE WHEN created_at >= ?1 AND purpose = 'script_llm_call' THEN total_tokens ELSE 0 END), 0) AS script_llm_tokens_24h,
                COALESCE(SUM(total_tokens), 0) AS total_tokens_all
            FROM llm_usage
            "#,
        )
        .bind(&cutoff)
        .fetch_one(&self.pool)
        .await?;
        Ok(row)
    }

    // ── Error Logs & Maintenance ─────────────────────────────────────────

    pub async fn record_error_log(&self, rec: &NewErrorLog) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT INTO error_logs (level, source, error_code, script_id, chat_id, message, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            "#,
        )
        .bind(&rec.level)
        .bind(&rec.source)
        .bind(&rec.error_code)
        .bind(rec.script_id)
        .bind(rec.chat_id)
        .bind(&rec.message)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        // Keep error_logs bounded
        sqlx::query(
            r#"
            DELETE FROM error_logs
            WHERE id NOT IN (SELECT id FROM error_logs ORDER BY id DESC LIMIT ?1)
            "#,
        )
        .bind(ERROR_LOGS_MAX_ROWS)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn list_error_logs(&self, limit: i64) -> Result<Vec<ErrorLogRow>> {
        let rows = sqlx::query_as::<_, ErrorLogRow>(
            "SELECT * FROM error_logs ORDER BY id DESC LIMIT ?1",
        )
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn clear_error_logs(&self) -> Result<u64> {
        let res = sqlx::query("DELETE FROM error_logs")
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected())
    }

    pub async fn prune_old_runs(&self, max_age_days: i64) -> Result<u64> {
        let cutoff = (Utc::now() - Duration::days(max_age_days.max(1))).to_rfc3339();
        let res = sqlx::query("DELETE FROM script_runs WHERE created_at < ?1")
            .bind(&cutoff)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected())
    }

    // ── Proposals (Natural-Language Drafts before Coding) ────────────────

    pub async fn create_proposal(&self, new: &NewProposal) -> Result<ProposalRow> {
        let now = Utc::now().to_rfc3339();
        let res = sqlx::query(
            r#"
            INSERT INTO proposals (
                chat_id, thread_id, reply_to_msg_id, reply_context_json,
                status, prompt_history_json, proposal_markdown, proposed_spec_json,
                created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, 'pending', ?5, ?6, ?7, ?8, ?8)
            "#,
        )
        .bind(new.chat_id)
        .bind(new.thread_id)
        .bind(new.reply_to_msg_id)
        .bind(&new.reply_context_json)
        .bind(&new.prompt_history_json)
        .bind(&new.proposal_markdown)
        .bind(&new.proposed_spec_json)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        let id = res.last_insert_rowid();
        self.get_proposal(id)
            .await?
            .context("Newly created proposal missing")
    }

    pub async fn set_proposal_context(
        &self,
        id: i64,
        pending_context_json: Option<&str>,
        consent_status: &str,
    ) -> Result<ProposalRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            UPDATE proposals
            SET pending_context_json = ?1, context_consent_status = ?2, updated_at = ?3
            WHERE id = ?4
            "#,
        )
        .bind(pending_context_json)
        .bind(consent_status)
        .bind(&now)
        .bind(id)
        .execute(&self.pool)
        .await?;
        self.get_proposal(id)
            .await?
            .with_context(|| format!("Proposal #{id} not found"))
    }

    pub async fn get_proposal(&self, id: i64) -> Result<Option<ProposalRow>> {
        let row = sqlx::query_as::<_, ProposalRow>("SELECT * FROM proposals WHERE id = ?1")
            .bind(id)
            .fetch_optional(&self.pool)
            .await?;
        Ok(row)
    }

    pub async fn get_proposal_by_bot_msg(
        &self,
        chat_id: i64,
        bot_msg_id: i64,
    ) -> Result<Option<ProposalRow>> {
        let row = sqlx::query_as::<_, ProposalRow>(
            "SELECT * FROM proposals WHERE chat_id = ?1 AND bot_msg_id = ?2 ORDER BY id DESC LIMIT 1",
        )
        .bind(chat_id)
        .bind(bot_msg_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn get_latest_pending_proposal_for_scope(
        &self,
        chat_id: i64,
        thread_id: Option<i64>,
    ) -> Result<Option<ProposalRow>> {
        let row = sqlx::query_as::<_, ProposalRow>(
            r#"
            SELECT * FROM proposals
            WHERE chat_id = ?1
              AND ((?2 IS NULL AND thread_id IS NULL) OR thread_id = ?2)
              AND status IN ('pending', 'steering')
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            "#,
        )
        .bind(chat_id)
        .bind(thread_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn list_proposals(&self, limit: i64) -> Result<Vec<ProposalRow>> {
        let rows = sqlx::query_as::<_, ProposalRow>(
            "SELECT * FROM proposals ORDER BY updated_at DESC, id DESC LIMIT ?1",
        )
        .bind(limit.clamp(1, 200))
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn update_proposal_content(
        &self,
        id: i64,
        prompt_history_json: &str,
        proposal_markdown: &str,
        proposed_spec_json: Option<&str>,
    ) -> Result<ProposalRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            UPDATE proposals SET
                prompt_history_json = ?1,
                proposal_markdown = ?2,
                proposed_spec_json = ?3,
                status = 'pending',
                updated_at = ?4
            WHERE id = ?5
            "#,
        )
        .bind(prompt_history_json)
        .bind(proposal_markdown)
        .bind(proposed_spec_json)
        .bind(&now)
        .bind(id)
        .execute(&self.pool)
        .await?;
        self.get_proposal(id)
            .await?
            .context("Updated proposal missing")
    }

    pub async fn set_proposal_bot_msg(&self, id: i64, bot_msg_id: i64) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query("UPDATE proposals SET bot_msg_id = ?1, updated_at = ?2 WHERE id = ?3")
            .bind(bot_msg_id)
            .bind(&now)
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    pub async fn set_proposal_status(&self, id: i64, status: &str) -> Result<ProposalRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query("UPDATE proposals SET status = ?1, updated_at = ?2 WHERE id = ?3")
            .bind(status)
            .bind(&now)
            .bind(id)
            .execute(&self.pool)
            .await?;
        self.get_proposal(id)
            .await?
            .with_context(|| format!("Proposal #{id} not found"))
    }

    pub async fn mark_proposal_implemented(
        &self,
        id: i64,
        script_id: i64,
    ) -> Result<ProposalRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            "UPDATE proposals SET status = 'implemented', script_id = ?1, updated_at = ?2 WHERE id = ?3",
        )
        .bind(script_id)
        .bind(&now)
        .bind(id)
        .execute(&self.pool)
        .await?;
        self.get_proposal(id)
            .await?
            .with_context(|| format!("Proposal #{id} not found"))
    }

    // ── Runtime Error Fix Proposals ──────────────────────────────────────

    pub async fn create_fix_proposal(&self, new: &NewFixProposal) -> Result<FixProposalRow> {
        let now = Utc::now().to_rfc3339();
        let caps_json = serde_json::to_string(&new.proposed_capabilities)?;
        let res = sqlx::query(
            r#"
            INSERT INTO script_fix_proposals (
                script_id, run_id, from_version, chat_id, thread_id,
                status, error_summary, diagnosis_text, fix_summary,
                proposed_code, proposed_capabilities_json, steering_history_json,
                created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, 'pending', ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?12)
            "#,
        )
        .bind(new.script_id)
        .bind(new.run_id)
        .bind(new.from_version)
        .bind(new.chat_id)
        .bind(new.thread_id)
        .bind(&new.error_summary)
        .bind(&new.diagnosis_text)
        .bind(&new.fix_summary)
        .bind(&new.proposed_code)
        .bind(&caps_json)
        .bind(&new.steering_history_json)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        let id = res.last_insert_rowid();
        self.get_fix_proposal(id)
            .await?
            .context("Newly created fix proposal missing")
    }

    pub async fn get_fix_proposal(&self, id: i64) -> Result<Option<FixProposalRow>> {
        let row = sqlx::query_as::<_, FixProposalRow>(
            "SELECT * FROM script_fix_proposals WHERE id = ?1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn get_fix_proposal_by_bot_msg(
        &self,
        chat_id: i64,
        bot_msg_id: i64,
    ) -> Result<Option<FixProposalRow>> {
        let row = sqlx::query_as::<_, FixProposalRow>(
            "SELECT * FROM script_fix_proposals WHERE chat_id = ?1 AND bot_msg_id = ?2 ORDER BY id DESC LIMIT 1",
        )
        .bind(chat_id)
        .bind(bot_msg_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn get_latest_pending_fix_for_scope(
        &self,
        chat_id: i64,
        thread_id: Option<i64>,
    ) -> Result<Option<FixProposalRow>> {
        let row = sqlx::query_as::<_, FixProposalRow>(
            r#"
            SELECT * FROM script_fix_proposals
            WHERE chat_id = ?1
              AND ((?2 IS NULL AND thread_id IS NULL) OR thread_id = ?2)
              AND status = 'pending'
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            "#,
        )
        .bind(chat_id)
        .bind(thread_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn list_fix_proposals(&self, limit: i64) -> Result<Vec<FixProposalRow>> {
        let rows = sqlx::query_as::<_, FixProposalRow>(
            "SELECT * FROM script_fix_proposals ORDER BY created_at DESC, id DESC LIMIT ?1",
        )
        .bind(limit.clamp(1, 200))
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn update_fix_proposal(
        &self,
        id: i64,
        diagnosis_text: &str,
        fix_summary: &str,
        proposed_code: &str,
        proposed_capabilities: &[String],
        steering_history_json: &str,
    ) -> Result<FixProposalRow> {
        let now = Utc::now().to_rfc3339();
        let caps_json = serde_json::to_string(proposed_capabilities)?;
        sqlx::query(
            r#"
            UPDATE script_fix_proposals SET
                diagnosis_text = ?1,
                fix_summary = ?2,
                proposed_code = ?3,
                proposed_capabilities_json = ?4,
                steering_history_json = ?5,
                status = 'pending',
                updated_at = ?6
            WHERE id = ?7
            "#,
        )
        .bind(diagnosis_text)
        .bind(fix_summary)
        .bind(proposed_code)
        .bind(&caps_json)
        .bind(steering_history_json)
        .bind(&now)
        .bind(id)
        .execute(&self.pool)
        .await?;
        self.get_fix_proposal(id)
            .await?
            .with_context(|| format!("Fix proposal #{id} not found"))
    }

    pub async fn set_fix_proposal_bot_msg(&self, id: i64, bot_msg_id: i64) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            "UPDATE script_fix_proposals SET bot_msg_id = ?1, updated_at = ?2 WHERE id = ?3",
        )
        .bind(bot_msg_id)
        .bind(&now)
        .bind(id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn set_fix_proposal_status(&self, id: i64, status: &str) -> Result<FixProposalRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query("UPDATE script_fix_proposals SET status = ?1, updated_at = ?2 WHERE id = ?3")
            .bind(status)
            .bind(&now)
            .bind(id)
            .execute(&self.pool)
            .await?;
        self.get_fix_proposal(id)
            .await?
            .with_context(|| format!("Fix proposal #{id} not found"))
    }

    // ── Bot-Sent Message Registry (Non-Impersonation Guard) ──────────────

    pub async fn record_bot_sent_message(
        &self,
        chat_id: i64,
        msg_id: i32,
        script_id: Option<i64>,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT OR REPLACE INTO bot_sent_messages (chat_id, msg_id, script_id, created_at)
            VALUES (?1, ?2, ?3, ?4)
            "#,
        )
        .bind(chat_id)
        .bind(msg_id as i64)
        .bind(script_id)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn is_bot_sent_message(
        &self,
        chat_id: i64,
        msg_id: i32,
        script_id: Option<i64>,
    ) -> Result<bool> {
        let count: i64 = match script_id {
            Some(sid) => {
                sqlx::query_scalar(
                    "SELECT COUNT(*) FROM bot_sent_messages WHERE chat_id = ?1 AND msg_id = ?2 AND script_id = ?3",
                )
                .bind(chat_id)
                .bind(msg_id as i64)
                .bind(sid)
                .fetch_one(&self.pool)
                .await?
            }
            None => {
                sqlx::query_scalar(
                    "SELECT COUNT(*) FROM bot_sent_messages WHERE chat_id = ?1 AND msg_id = ?2",
                )
                .bind(chat_id)
                .bind(msg_id as i64)
                .fetch_one(&self.pool)
                .await?
            }
        };
        Ok(count > 0)
    }

    // ── Build Logs & LLM CoT Traces ──────────────────────────────────────

    pub async fn record_build_trace(&self, trace: &NewBuildTrace) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        let res = sqlx::query(
            r#"
            INSERT INTO build_traces (
                entity_kind, entity_id, stage, status, provider, model,
                duration_ms, tokens, reasoning_text, log_text, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            "#,
        )
        .bind(&trace.entity_kind)
        .bind(trace.entity_id)
        .bind(&trace.stage)
        .bind(&trace.status)
        .bind(&trace.provider)
        .bind(&trace.model)
        .bind(trace.duration_ms)
        .bind(trace.tokens)
        .bind(&trace.reasoning_text)
        .bind(&trace.log_text)
        .bind(&now)
        .execute(&self.pool)
        .await?;

        let id = res.last_insert_rowid();

        let _ = sqlx::query(
            r#"
            DELETE FROM build_traces
            WHERE id NOT IN (SELECT id FROM build_traces ORDER BY id DESC LIMIT ?1)
            "#,
        )
        .bind(BUILD_TRACES_MAX_ROWS)
        .execute(&self.pool)
        .await;

        Ok(id)
    }

    pub async fn attach_traces_to_entity(
        &self,
        trace_ids: &[i64],
        entity_kind: &str,
        entity_id: i64,
    ) -> Result<()> {
        for &tid in trace_ids {
            sqlx::query(
                "UPDATE build_traces SET entity_kind = ?1, entity_id = ?2 WHERE id = ?3",
            )
            .bind(entity_kind)
            .bind(entity_id)
            .bind(tid)
            .execute(&self.pool)
            .await?;
        }
        Ok(())
    }

    pub async fn list_build_traces(
        &self,
        entity_kind: Option<&str>,
        entity_id: Option<i64>,
        limit: i64,
    ) -> Result<Vec<BuildTraceRow>> {
        let lim = limit.clamp(1, 200);
        let rows = match (entity_kind, entity_id) {
            (Some(kind), Some(eid)) => {
                sqlx::query_as::<_, BuildTraceRow>(
                    "SELECT * FROM build_traces WHERE entity_kind = ?1 AND entity_id = ?2 ORDER BY id DESC LIMIT ?3",
                )
                .bind(kind)
                .bind(eid)
                .bind(lim)
                .fetch_all(&self.pool)
                .await?
            }
            (Some(kind), None) => {
                sqlx::query_as::<_, BuildTraceRow>(
                    "SELECT * FROM build_traces WHERE entity_kind = ?1 ORDER BY id DESC LIMIT ?2",
                )
                .bind(kind)
                .bind(lim)
                .fetch_all(&self.pool)
                .await?
            }
            _ => {
                sqlx::query_as::<_, BuildTraceRow>(
                    "SELECT * FROM build_traces ORDER BY id DESC LIMIT ?1",
                )
                .bind(lim)
                .fetch_all(&self.pool)
                .await?
            }
        };
        Ok(rows)
    }

    pub async fn clear_build_traces(&self) -> Result<u64> {
        let res = sqlx::query("DELETE FROM build_traces")
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected())
    }

    // ── v2 Architecture Helpers: Names, Runners, Shadow Mode, Workers, Control Topics, Confirmations ──

    pub async fn get_script_by_name(&self, name: &str) -> Result<Option<ScriptRow>> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let row = sqlx::query_as::<_, ScriptRow>(
            "SELECT * FROM scripts WHERE LOWER(name) = LOWER(?1) ORDER BY id ASC LIMIT 1",
        )
        .bind(trimmed)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn ensure_unique_script_name(&self, base: &str) -> Result<String> {
        let clean: String = base
            .trim()
            .to_lowercase()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let slug = clean.trim_matches('-').to_string();
        let candidate_base = if slug.is_empty() {
            "script".to_string()
        } else {
            slug
        };
        if self.get_script_by_name(&candidate_base).await?.is_none() {
            return Ok(candidate_base);
        }
        for n in 2..=999 {
            let cand = format!("{candidate_base}-{n}");
            if self.get_script_by_name(&cand).await?.is_none() {
                return Ok(cand);
            }
        }
        Ok(format!("{candidate_base}-{}", Utc::now().timestamp()))
    }

    pub async fn list_active_scripts_for_scope_and_runner(
        &self,
        chat_id: i64,
        thread_id: i64,
        runner_filter: &str,
    ) -> Result<Vec<ScriptRow>> {
        let rows = if runner_filter == "userbot:*" {
            sqlx::query_as::<_, ScriptRow>(
                r#"
                SELECT DISTINCT s.*
                FROM scripts s
                INNER JOIN script_scopes sc ON sc.script_id = s.id
                WHERE s.status = 'active'
                  AND s.runner IN ('userbot:silent', 'userbot:active')
                  AND sc.chat_id = ?1
                  AND (sc.thread_id IS NULL OR sc.thread_id = ?2)
                  AND s.trigger_kind IN ('on_message', 'hybrid')
                ORDER BY s.id ASC
                "#,
            )
            .bind(chat_id)
            .bind(thread_id)
            .fetch_all(&self.pool)
            .await?
        } else {
            sqlx::query_as::<_, ScriptRow>(
                r#"
                SELECT DISTINCT s.*
                FROM scripts s
                INNER JOIN script_scopes sc ON sc.script_id = s.id
                WHERE s.status = 'active'
                  AND s.runner = ?3
                  AND sc.chat_id = ?1
                  AND (sc.thread_id IS NULL OR sc.thread_id = ?2)
                  AND s.trigger_kind IN ('on_message', 'hybrid')
                ORDER BY s.id ASC
                "#,
            )
            .bind(chat_id)
            .bind(thread_id)
            .bind(runner_filter)
            .fetch_all(&self.pool)
            .await?
        };
        Ok(rows)
    }

    pub async fn is_scope_whitelisted(
        &self,
        script_id: i64,
        chat_id: i64,
        thread_id: Option<i64>,
    ) -> Result<bool> {
        let row: Option<(i64,)> = sqlx::query_as(
            r#"
            SELECT 1
            FROM script_scopes
            WHERE script_id = ?1
              AND chat_id = ?2
              AND (thread_id IS NULL OR (?3 IS NOT NULL AND thread_id = ?3))
            LIMIT 1
            "#,
        )
        .bind(script_id)
        .bind(chat_id)
        .bind(thread_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.is_some())
    }

    pub async fn set_script_runner(
        &self,
        script_id: i64,
        runner: &str,
        shadow_mode: bool,
        active_confirmed: bool,
    ) -> Result<ScriptRow> {
        let now = Utc::now().to_rfc3339();
        let confirmed_at = if active_confirmed {
            Some(now.clone())
        } else {
            None
        };
        sqlx::query(
            r#"
            UPDATE scripts
            SET runner = ?1,
                shadow_mode = ?2,
                active_confirmed_at = COALESCE(?3, active_confirmed_at),
                updated_at = ?4
            WHERE id = ?5
            "#,
        )
        .bind(runner)
        .bind(if shadow_mode { 1i64 } else { 0i64 })
        .bind(confirmed_at)
        .bind(&now)
        .bind(script_id)
        .execute(&self.pool)
        .await?;

        self.get_script(script_id)
            .await?
            .with_context(|| format!("Script #{script_id} not found"))
    }

    pub async fn set_script_shadow_mode(&self, script_id: i64, shadow: bool) -> Result<ScriptRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query("UPDATE scripts SET shadow_mode = ?1, updated_at = ?2 WHERE id = ?3")
            .bind(if shadow { 1i64 } else { 0i64 })
            .bind(&now)
            .bind(script_id)
            .execute(&self.pool)
            .await?;
        self.get_script(script_id)
            .await?
            .with_context(|| format!("Script #{script_id} not found"))
    }

    pub async fn set_proposal_v2_meta(
        &self,
        proposal_id: i64,
        target_runner: &str,
        origin_msg_id: Option<i64>,
        control_topic_id: Option<i64>,
    ) -> Result<ProposalRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            UPDATE proposals
            SET target_runner = ?1,
                origin_msg_id = COALESCE(?2, origin_msg_id),
                control_topic_id = COALESCE(?3, control_topic_id),
                updated_at = ?4
            WHERE id = ?5
            "#,
        )
        .bind(target_runner)
        .bind(origin_msg_id)
        .bind(control_topic_id)
        .bind(&now)
        .bind(proposal_id)
        .execute(&self.pool)
        .await?;
        self.get_proposal(proposal_id)
            .await?
            .with_context(|| format!("Proposal #{proposal_id} not found"))
    }

    pub async fn set_proposal_sanitized_context(
        &self,
        proposal_id: i64,
        sanitized_json: Option<&str>,
        consent_status: &str,
    ) -> Result<ProposalRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            UPDATE proposals
            SET sanitized_context_json = ?1,
                context_consent_status = ?2,
                updated_at = ?3
            WHERE id = ?4
            "#,
        )
        .bind(sanitized_json)
        .bind(consent_status)
        .bind(&now)
        .bind(proposal_id)
        .execute(&self.pool)
        .await?;
        self.get_proposal(proposal_id)
            .await?
            .with_context(|| format!("Proposal #{proposal_id} not found"))
    }

    // ── Worker Bots ──────────────────────────────────────────────────────

    pub async fn list_worker_bots(&self) -> Result<Vec<WorkerBotRow>> {
        let rows = sqlx::query_as::<_, WorkerBotRow>(
            "SELECT * FROM worker_bots ORDER BY alias ASC",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn get_worker_bot(&self, alias: &str) -> Result<Option<WorkerBotRow>> {
        let row = sqlx::query_as::<_, WorkerBotRow>(
            "SELECT * FROM worker_bots WHERE LOWER(alias) = LOWER(?1)",
        )
        .bind(alias.trim())
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn upsert_worker_bot(
        &self,
        alias: &str,
        token: &str,
        enabled: bool,
    ) -> Result<WorkerBotRow> {
        let clean = alias.trim().to_lowercase();
        if clean.is_empty()
            || !clean
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            bail!("Invalid worker bot alias '{alias}'");
        }
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT INTO worker_bots (alias, token, enabled, status, created_at, updated_at)
            VALUES (?1, ?2, ?3, 'stopped', ?4, ?4)
            ON CONFLICT(alias) DO UPDATE SET
                token = CASE WHEN length(excluded.token) > 0 THEN excluded.token ELSE worker_bots.token END,
                enabled = excluded.enabled,
                updated_at = excluded.updated_at
            "#,
        )
        .bind(&clean)
        .bind(token.trim())
        .bind(if enabled { 1i64 } else { 0i64 })
        .bind(&now)
        .execute(&self.pool)
        .await?;
        self.get_worker_bot(&clean)
            .await?
            .context("Upserted worker bot missing")
    }

    pub async fn update_worker_bot_runtime(
        &self,
        alias: &str,
        bot_user_id: Option<i64>,
        username: Option<&str>,
        display_name: Option<&str>,
        status: &str,
        last_error: Option<&str>,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            UPDATE worker_bots
            SET bot_user_id = COALESCE(?1, bot_user_id),
                username = COALESCE(?2, username),
                display_name = COALESCE(?3, display_name),
                status = ?4,
                last_error = ?5,
                updated_at = ?6
            WHERE LOWER(alias) = LOWER(?7)
            "#,
        )
        .bind(bot_user_id)
        .bind(username)
        .bind(display_name)
        .bind(status)
        .bind(last_error)
        .bind(&now)
        .bind(alias)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn delete_worker_bot(&self, alias: &str) -> Result<bool> {
        let res = sqlx::query("DELETE FROM worker_bots WHERE LOWER(alias) = LOWER(?1)")
            .bind(alias.trim())
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
    }

    // ── Control Bot DM Topics ────────────────────────────────────────────

    pub async fn get_control_topic(&self, topic_key: &str) -> Result<Option<ControlBotTopicRow>> {
        let row = sqlx::query_as::<_, ControlBotTopicRow>(
            "SELECT * FROM control_bot_topics WHERE topic_key = ?1",
        )
        .bind(topic_key)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn list_control_topics(&self) -> Result<Vec<ControlBotTopicRow>> {
        let rows = sqlx::query_as::<_, ControlBotTopicRow>(
            "SELECT * FROM control_bot_topics ORDER BY topic_key ASC",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn upsert_control_topic(
        &self,
        topic_key: &str,
        thread_id: i64,
        title: &str,
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            r#"
            INSERT INTO control_bot_topics (topic_key, thread_id, title, updated_at)
            VALUES (?1, ?2, ?3, ?4)
            ON CONFLICT(topic_key) DO UPDATE SET
                thread_id = excluded.thread_id,
                title = excluded.title,
                updated_at = excluded.updated_at
            "#,
        )
        .bind(topic_key)
        .bind(thread_id)
        .bind(title)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    // ── Shadow Outputs ───────────────────────────────────────────────────

    pub async fn record_shadow_output(
        &self,
        script_id: i64,
        run_id: Option<i64>,
        chat_id: i64,
        thread_id: Option<i64>,
        action_kind: &str,
        payload_json: &str,
    ) -> Result<i64> {
        let now = Utc::now().to_rfc3339();
        let res = sqlx::query(
            r#"
            INSERT INTO shadow_outputs (script_id, run_id, chat_id, thread_id, action_kind, payload_json, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            "#,
        )
        .bind(script_id)
        .bind(run_id)
        .bind(chat_id)
        .bind(thread_id)
        .bind(action_kind)
        .bind(payload_json)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        Ok(res.last_insert_rowid())
    }

    pub async fn list_shadow_outputs(
        &self,
        script_id: Option<i64>,
        limit: i64,
    ) -> Result<Vec<ShadowOutputRow>> {
        let lim = limit.clamp(1, 200);
        let rows = match script_id {
            Some(sid) => {
                sqlx::query_as::<_, ShadowOutputRow>(
                    "SELECT * FROM shadow_outputs WHERE script_id = ?1 ORDER BY id DESC LIMIT ?2",
                )
                .bind(sid)
                .bind(lim)
                .fetch_all(&self.pool)
                .await?
            }
            None => {
                sqlx::query_as::<_, ShadowOutputRow>(
                    "SELECT * FROM shadow_outputs ORDER BY id DESC LIMIT ?1",
                )
                .bind(lim)
                .fetch_all(&self.pool)
                .await?
            }
        };
        Ok(rows)
    }

    // ── Pending Owner Confirmations ──────────────────────────────────────

    pub async fn create_confirmation(
        &self,
        kind: &str,
        script_id: i64,
        payload_json: &str,
    ) -> Result<PendingConfirmationRow> {
        let now = Utc::now().to_rfc3339();
        let res = sqlx::query(
            r#"
            INSERT INTO pending_confirmations (kind, script_id, payload_json, status, created_at, updated_at)
            VALUES (?1, ?2, ?3, 'pending', ?4, ?4)
            "#,
        )
        .bind(kind)
        .bind(script_id)
        .bind(payload_json)
        .bind(&now)
        .execute(&self.pool)
        .await?;
        let id = res.last_insert_rowid();
        self.get_confirmation(id)
            .await?
            .context("Created confirmation missing")
    }

    pub async fn get_confirmation(&self, id: i64) -> Result<Option<PendingConfirmationRow>> {
        let row = sqlx::query_as::<_, PendingConfirmationRow>(
            "SELECT * FROM pending_confirmations WHERE id = ?1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row)
    }

    pub async fn list_pending_confirmations(&self) -> Result<Vec<PendingConfirmationRow>> {
        let rows = sqlx::query_as::<_, PendingConfirmationRow>(
            "SELECT * FROM pending_confirmations WHERE status = 'pending' ORDER BY id DESC LIMIT 50",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn set_confirmation_msg_id(&self, id: i64, msg_id: i64) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query("UPDATE pending_confirmations SET control_msg_id = ?1, updated_at = ?2 WHERE id = ?3")
            .bind(msg_id)
            .bind(&now)
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    pub async fn resolve_confirmation(
        &self,
        id: i64,
        status: &str,
    ) -> Result<PendingConfirmationRow> {
        let now = Utc::now().to_rfc3339();
        sqlx::query("UPDATE pending_confirmations SET status = ?1, updated_at = ?2 WHERE id = ?3")
            .bind(status)
            .bind(&now)
            .bind(id)
            .execute(&self.pool)
            .await?;
        self.get_confirmation(id)
            .await?
            .with_context(|| format!("Confirmation #{id} not found"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn script_lifecycle_kv_and_revisions_work() {
        let db = Db::connect("sqlite::memory:").await.unwrap();
        db.upsert_chat(-100123, Some(99), "supergroup", "Dev Chat", Some("devchat"), true)
            .await
            .unwrap();
        db.upsert_topic(-100123, 42, "Leaderboard").await.unwrap();

        let script = db
            .create_script(&NewScript {
                name: "weekly-board".into(),
                description: "Posts weekly rankings".into(),
                prompt: "Create a weekly leaderboard".into(),
                code: "async function run(ctx) { log.info('hi'); }".into(),
                chat_id: -100123,
                thread_id: Some(42),
                trigger_kind: "one_shot".into(),
                cron_expr: None,
                match_regex: None,
                capabilities: vec!["read_history".into(), "kv_storage".into()],
                max_writes_per_run: 5,
            })
            .await
            .unwrap();

        assert_eq!(script.status, "draft");
        assert_eq!(script.version, 1);

        let approved = db.approve_script(script.id, None).await.unwrap();
        assert_eq!(approved.status, "active");

        // Revising returns script to draft and increments version
        let revised = db
            .revise_script(
                script.id,
                &ScriptUpdate {
                    name: "weekly-board".into(),
                    description: "Updated rankings".into(),
                    prompt: "Include reactions".into(),
                    code: "async function run(ctx) { log.info('v2'); }".into(),
                    trigger_kind: "on_message".into(),
                    cron_expr: None,
                    match_regex: Some("^!board".into()),
                    capabilities: vec!["read_history".into(), "send_message".into()],
                    max_writes_per_run: 3,
                },
            )
            .await
            .unwrap();
        assert_eq!(revised.status, "draft");
        assert_eq!(revised.version, 2);
        assert_eq!(db.list_script_revisions(script.id).await.unwrap().len(), 2);

        // KV isolation & quota
        db.kv_set(script.id, "score:alice", "10").await.unwrap();
        let next = db.kv_incr(script.id, "score:alice", 2.5).await.unwrap();
        assert!((next - 12.5).abs() < 1e-6);
        assert!(db
            .kv_set(script.id, "huge", &"x".repeat(KV_MAX_VALUE_BYTES + 1))
            .await
            .is_err());
    }
}
