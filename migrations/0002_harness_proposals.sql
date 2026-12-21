-- tgfucina v2 schema: interactive proposals, runtime error fix proposals,
-- bot-sent message registry (non-impersonation), and rich script revision metadata.

CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    thread_id INTEGER,
    reply_to_msg_id INTEGER,
    reply_context_json TEXT,
    bot_msg_id INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    prompt_history_json TEXT NOT NULL DEFAULT '[]',
    proposal_markdown TEXT NOT NULL DEFAULT '',
    proposed_spec_json TEXT,
    script_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (script_id) REFERENCES scripts (id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_proposals_status
    ON proposals (status, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_proposals_bot_msg
    ON proposals (chat_id, bot_msg_id);

CREATE TABLE IF NOT EXISTS script_fix_proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    script_id INTEGER NOT NULL,
    run_id INTEGER,
    from_version INTEGER NOT NULL,
    chat_id INTEGER NOT NULL,
    thread_id INTEGER,
    bot_msg_id INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    error_summary TEXT NOT NULL,
    diagnosis_text TEXT NOT NULL,
    fix_summary TEXT NOT NULL,
    proposed_code TEXT NOT NULL,
    proposed_capabilities_json TEXT NOT NULL,
    steering_history_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (script_id) REFERENCES scripts (id) ON DELETE CASCADE,
    FOREIGN KEY (run_id) REFERENCES script_runs (id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_fix_proposals_status
    ON script_fix_proposals (status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_fix_proposals_bot_msg
    ON script_fix_proposals (chat_id, bot_msg_id);

CREATE TABLE IF NOT EXISTS bot_sent_messages (
    chat_id INTEGER NOT NULL,
    msg_id INTEGER NOT NULL,
    script_id INTEGER,
    created_at TEXT NOT NULL,
    PRIMARY KEY (chat_id, msg_id)
);

CREATE INDEX IF NOT EXISTS idx_bot_sent_messages_script
    ON bot_sent_messages (script_id, created_at DESC);

ALTER TABLE script_revisions ADD COLUMN change_summary TEXT NOT NULL DEFAULT '';
ALTER TABLE script_revisions ADD COLUMN change_source TEXT NOT NULL DEFAULT 'initial';
ALTER TABLE script_revisions ADD COLUMN test_report_json TEXT;
