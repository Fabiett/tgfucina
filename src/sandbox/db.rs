use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use sqlx::sqlite::{
    SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteRow, SqliteSynchronous,
};
use sqlx::{Column, Row, SqlitePool, TypeInfo, ValueRef};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SANDBOX_DB_MAX_ROWS: usize = 500;
const MAX_SQL_BYTES: usize = 32 * 1024;
const SQLITE_PAGE_SIZE: usize = 4096;

static TEMP_DB_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize)]
pub struct ExecSummary {
    pub changes: u64,
    #[serde(rename = "lastInsertRowid")]
    pub last_insert_rowid: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SandboxTableInfo {
    pub name: String,
    pub row_count: i64,
    pub sql: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SandboxDbStats {
    pub script_id: i64,
    pub size_bytes: u64,
    pub max_bytes: u64,
    pub tables: Vec<SandboxTableInfo>,
}

/// Isolated lightweight SQLite database dedicated to a single sandboxed script.
/// In `dry_run` mode, opens either a temporary isolated clone of the script's DB
/// (cleaned up on drop) or an in-memory SQLite instance so dry-runs never mutate live data.
pub struct SandboxDb {
    pool: SqlitePool,
    temp_file: Option<PathBuf>,
}

impl Drop for SandboxDb {
    fn drop(&mut self) {
        if let Some(ref p) = self.temp_file {
            let _ = std::fs::remove_file(p);
            let _ = std::fs::remove_file(format!("{}-wal", p.display()));
            let _ = std::fs::remove_file(format!("{}-shm", p.display()));
        }
    }
}

impl SandboxDb {
    pub fn script_db_path(base_dir: &Path, script_id: i64) -> PathBuf {
        base_dir.join(format!("script_{script_id}.db"))
    }

    pub fn file_size_bytes(base_dir: &Path, script_id: i64) -> u64 {
        let p = Self::script_db_path(base_dir, script_id);
        std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0)
    }

    pub fn reset_script_db(base_dir: &Path, script_id: i64) -> Result<()> {
        let p = Self::script_db_path(base_dir, script_id);
        for candidate in [
            p.clone(),
            PathBuf::from(format!("{}-wal", p.display())),
            PathBuf::from(format!("{}-shm", p.display())),
        ] {
            if candidate.exists() {
                std::fs::remove_file(&candidate).with_context(|| {
                    format!("Failed removing sandbox DB file {}", candidate.display())
                })?;
            }
        }
        Ok(())
    }

    /// Opens an isolated SQLite database for `script_id`.
    pub async fn open_for_script(
        base_dir: &Path,
        script_id: i64,
        max_mb: usize,
        dry_run: bool,
    ) -> Result<Self> {
        let max_bytes = max_mb.clamp(1, 32) * 1024 * 1024;
        let max_pages = (max_bytes / SQLITE_PAGE_SIZE).max(64) as i64;

        let (url, temp_file) = if dry_run || script_id <= 0 {
            let live_path = Self::script_db_path(base_dir, script_id);
            if script_id > 0 && live_path.exists() {
                let seq = TEMP_DB_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp = std::env::temp_dir().join(format!(
                    "tgfucina_dryrun_{script_id}_{}_{seq}.db",
                    std::process::id()
                ));
                if std::fs::copy(&live_path, &tmp).is_ok() {
                    (format!("sqlite://{}?mode=rwc", tmp.display()), Some(tmp))
                } else {
                    ("sqlite::memory:".to_string(), None)
                }
            } else {
                ("sqlite::memory:".to_string(), None)
            }
        } else {
            std::fs::create_dir_all(base_dir).with_context(|| {
                format!(
                    "Failed creating sandbox DB directory {}",
                    base_dir.display()
                )
            })?;
            let path = Self::script_db_path(base_dir, script_id);
            (format!("sqlite://{}?mode=rwc", path.display()), None)
        };

        let opts = SqliteConnectOptions::from_str(&url)
            .with_context(|| format!("Invalid sandbox SQLite URL: {url}"))?
            .create_if_missing(true)
            .journal_mode(if url.contains(":memory:") {
                SqliteJournalMode::Memory
            } else {
                SqliteJournalMode::Delete
            })
            .synchronous(SqliteSynchronous::Normal)
            .foreign_keys(true)
            .busy_timeout(std::time::Duration::from_secs(2));

        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(opts)
            .await
            .context("Failed opening per-sandbox SQLite database")?;

        // Enforce hard database size quota in SQLite itself
        sqlx::query(&format!("PRAGMA max_page_count = {max_pages}"))
            .execute(&pool)
            .await
            .context("Failed setting sandbox DB max_page_count")?;

        Ok(Self { pool, temp_file })
    }

    /// Executes a DML/DDL statement (`CREATE TABLE`, `INSERT`, `UPDATE`, `DELETE`, etc.).
    pub async fn exec(
        &self,
        sql: &str,
        params: &[serde_json::Value],
    ) -> Result<ExecSummary> {
        validate_sandbox_sql(sql, false)?;

        if params.is_empty() && has_multiple_statements(sql) {
            let res = sqlx::raw_sql(sql)
                .execute(&self.pool)
                .await
                .map_err(|e| anyhow!("SandboxDb exec error: {e}"))?;
            return Ok(ExecSummary {
                changes: res.rows_affected(),
                last_insert_rowid: res.last_insert_rowid(),
            });
        }

        let mut q = sqlx::query(sql);
        for p in params {
            q = bind_json_value(q, p);
        }
        let res = q
            .execute(&self.pool)
            .await
            .map_err(|e| anyhow!("SandboxDb exec error: {e}"))?;
        Ok(ExecSummary {
            changes: res.rows_affected(),
            last_insert_rowid: res.last_insert_rowid(),
        })
    }

    /// Runs a query and returns up to `SANDBOX_DB_MAX_ROWS` rows as JSON objects.
    pub async fn query(
        &self,
        sql: &str,
        params: &[serde_json::Value],
        read_only_only: bool,
    ) -> Result<Vec<serde_json::Value>> {
        validate_sandbox_sql(sql, read_only_only)?;
        let mut q = sqlx::query(sql);
        for p in params {
            q = bind_json_value(q, p);
        }
        let rows = q
            .fetch_all(&self.pool)
            .await
            .map_err(|e| anyhow!("SandboxDb query error: {e}"))?;

        let mut out = Vec::with_capacity(rows.len().min(SANDBOX_DB_MAX_ROWS));
        for row in rows.into_iter().take(SANDBOX_DB_MAX_ROWS) {
            out.push(sqlite_row_to_json(&row));
        }
        Ok(out)
    }

    pub async fn query_one(
        &self,
        sql: &str,
        params: &[serde_json::Value],
    ) -> Result<Option<serde_json::Value>> {
        let rows = self.query(sql, params, false).await?;
        Ok(rows.into_iter().next())
    }

    pub async fn list_tables(&self) -> Result<Vec<SandboxTableInfo>> {
        let rows = sqlx::query(
            "SELECT name, COALESCE(sql, '') as ddl FROM sqlite_master
             WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
             ORDER BY name ASC",
        )
        .fetch_all(&self.pool)
        .await?;

        let mut tables = Vec::with_capacity(rows.len());
        for row in rows {
            let name: String = row.try_get("name")?;
            let sql: String = row.try_get("ddl")?;
            let quoted = quote_ident(&name);
            let count: i64 = sqlx::query_scalar(&format!("SELECT COUNT(*) FROM {quoted}"))
                .fetch_one(&self.pool)
                .await
                .unwrap_or(0);
            tables.push(SandboxTableInfo {
                name,
                row_count: count,
                sql,
            });
        }
        Ok(tables)
    }

    pub async fn preview_table(&self, table: &str, limit: usize) -> Result<Vec<serde_json::Value>> {
        let exists: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        )
        .bind(table)
        .fetch_one(&self.pool)
        .await?;
        if exists == 0 {
            bail!("Table '{table}' does not exist in this sandbox DB");
        }
        let lim = limit.clamp(1, 200);
        let quoted = quote_ident(table);
        let rows = sqlx::query(&format!("SELECT * FROM {quoted} LIMIT {lim}"))
            .fetch_all(&self.pool)
            .await?;
        Ok(rows.iter().map(sqlite_row_to_json).collect())
    }

    pub async fn inspect_stats(
        base_dir: &Path,
        script_id: i64,
        max_mb: usize,
    ) -> Result<SandboxDbStats> {
        let size_bytes = Self::file_size_bytes(base_dir, script_id);
        let max_bytes = (max_mb.clamp(1, 32) * 1024 * 1024) as u64;
        let path = Self::script_db_path(base_dir, script_id);
        if !path.exists() {
            return Ok(SandboxDbStats {
                script_id,
                size_bytes: 0,
                max_bytes,
                tables: Vec::new(),
            });
        }
        let db = Self::open_for_script(base_dir, script_id, max_mb, true).await?;
        let tables = db.list_tables().await?;
        Ok(SandboxDbStats {
            script_id,
            size_bytes,
            max_bytes,
            tables,
        })
    }
}

fn quote_ident(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

/// Validates SQL before running inside a script's isolated SQLite database.
/// Blocks statements that could escape the sandbox file (`ATTACH`, `DETACH`, `PRAGMA`,
/// `VACUUM`, `load_extension`).
pub fn validate_sandbox_sql(sql: &str, read_only_only: bool) -> Result<()> {
    let trimmed = sql.trim();
    if trimmed.is_empty() {
        bail!("SQL query must not be empty");
    }
    if trimmed.len() > MAX_SQL_BYTES {
        bail!("SQL query exceeds max size ({MAX_SQL_BYTES} bytes)");
    }

    let stripped = strip_sql_comments_and_strings(trimmed);
    let upper = stripped.to_uppercase();
    let tokens: Vec<&str> = upper
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .collect();

    for forbidden in ["ATTACH", "DETACH", "PRAGMA", "VACUUM", "LOAD_EXTENSION"] {
        if tokens.contains(&forbidden) {
            bail!("Forbidden SQL keyword '{forbidden}' in sandbox database");
        }
    }

    if read_only_only {
        let first = tokens.first().copied().unwrap_or("");
        if !matches!(first, "SELECT" | "WITH" | "EXPLAIN") {
            bail!("Read-only explorer only permits SELECT/WITH queries");
        }
        for write_kw in [
            "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE",
        ] {
            if tokens.contains(&write_kw) {
                bail!("Read-only explorer forbids write keyword '{write_kw}'");
            }
        }
    }

    Ok(())
}

fn has_multiple_statements(sql: &str) -> bool {
    let stripped = strip_sql_comments_and_strings(sql);
    let trimmed = stripped.trim().trim_end_matches(';');
    trimmed.contains(';')
}

fn strip_sql_comments_and_strings(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
        } else if bytes[i] == b'\'' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\'' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str(" '' ");
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn bind_json_value<'q>(
    q: sqlx::query::Query<'q, sqlx::Sqlite, sqlx::sqlite::SqliteArguments<'q>>,
    val: &'q serde_json::Value,
) -> sqlx::query::Query<'q, sqlx::Sqlite, sqlx::sqlite::SqliteArguments<'q>> {
    match val {
        serde_json::Value::Null => q.bind(None::<String>),
        serde_json::Value::Bool(b) => q.bind(if *b { 1i64 } else { 0i64 }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                q.bind(i)
            } else if let Some(u) = n.as_u64() {
                q.bind(u as i64)
            } else {
                q.bind(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => q.bind(s.as_str()),
        other => q.bind(other.to_string()),
    }
}

fn sqlite_row_to_json(row: &SqliteRow) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for (idx, col) in row.columns().iter().enumerate() {
        let name = col.name().to_string();
        let val = match row.try_get_raw(idx) {
            Ok(raw) if raw.is_null() => serde_json::Value::Null,
            Ok(raw) => {
                let type_info = raw.type_info();
                let type_name = type_info.name();
                match type_name {
                    "INTEGER" => row
                        .try_get::<i64, _>(idx)
                        .map(serde_json::Value::from)
                        .unwrap_or(serde_json::Value::Null),
                    "REAL" => row
                        .try_get::<f64, _>(idx)
                        .map(serde_json::Value::from)
                        .unwrap_or(serde_json::Value::Null),
                    "BLOB" => row
                        .try_get::<Vec<u8>, _>(idx)
                        .map(|b| serde_json::Value::String(hex_preview(&b)))
                        .unwrap_or(serde_json::Value::Null),
                    _ => {
                        if let Ok(s) = row.try_get::<String, _>(idx) {
                            serde_json::Value::String(s)
                        } else if let Ok(i) = row.try_get::<i64, _>(idx) {
                            serde_json::Value::from(i)
                        } else if let Ok(f) = row.try_get::<f64, _>(idx) {
                            serde_json::Value::from(f)
                        } else {
                            serde_json::Value::Null
                        }
                    }
                }
            }
            Err(_) => serde_json::Value::Null,
        };
        map.insert(name, val);
    }
    serde_json::Value::Object(map)
}

fn hex_preview(bytes: &[u8]) -> String {
    let mut s = String::from("0x");
    for b in bytes.iter().take(64) {
        s.push_str(&format!("{b:02x}"));
    }
    if bytes.len() > 64 {
        s.push('…');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn sandbox_db_isolates_scripts_and_blocks_escape_sql() {
        let tmp = std::env::temp_dir().join(format!("tgfucina_sbdb_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);

        let db1 = SandboxDb::open_for_script(&tmp, 1, 2, false).await.unwrap();
        let db2 = SandboxDb::open_for_script(&tmp, 2, 2, false).await.unwrap();

        db1.exec(
            "CREATE TABLE scores (user TEXT PRIMARY KEY, pts INTEGER NOT NULL); \
             INSERT INTO scores VALUES ('alice', 10);",
            &[],
        )
        .await
        .unwrap();

        let rows1 = db1
            .query("SELECT user, pts FROM scores WHERE pts >= ?", &[serde_json::json!(5)], false)
            .await
            .unwrap();
        assert_eq!(rows1.len(), 1);
        assert_eq!(rows1[0]["user"], "alice");
        assert_eq!(rows1[0]["pts"], 10);

        // Script 2's DB must not see script 1's table
        assert!(db2.query("SELECT * FROM scores", &[], false).await.is_err());

        // Dry-run clone sees live rows without mutating live DB
        let dry = SandboxDb::open_for_script(&tmp, 1, 2, true).await.unwrap();
        dry.exec("UPDATE scores SET pts = 999 WHERE user = 'alice'", &[])
            .await
            .unwrap();
        drop(dry);
        let live_after = db1
            .query_one("SELECT pts FROM scores WHERE user = 'alice'", &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(live_after["pts"], 10);

        // Escape attempts blocked
        assert!(db1.exec("ATTACH DATABASE '/tmp/x.db' AS x", &[]).await.is_err());
        assert!(db1.exec("PRAGMA journal_mode = OFF", &[]).await.is_err());
        assert!(db1.exec("VACUUM INTO '/tmp/leak.db'", &[]).await.is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
