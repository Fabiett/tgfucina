-- Multi-channel shared-sandbox script scopes (origin scope + additional attached scopes)

CREATE TABLE IF NOT EXISTS script_scopes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    script_id INTEGER NOT NULL,
    chat_id INTEGER NOT NULL,
    thread_id INTEGER,
    created_at TEXT NOT NULL,
    FOREIGN KEY (script_id) REFERENCES scripts (id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_script_scopes_unique
    ON script_scopes (script_id, chat_id, COALESCE(thread_id, -1));

CREATE INDEX IF NOT EXISTS idx_script_scopes_lookup
    ON script_scopes (chat_id, thread_id);

INSERT OR IGNORE INTO script_scopes (script_id, chat_id, thread_id, created_at)
SELECT id, chat_id, thread_id, created_at FROM scripts;
