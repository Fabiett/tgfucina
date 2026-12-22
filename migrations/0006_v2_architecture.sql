-- tgfucina v2 architecture migration (100% additive; preserves all existing scripts, script_scopes, script_kv, and sandboxes/script_<id>.db)

ALTER TABLE scripts ADD COLUMN runner TEXT NOT NULL DEFAULT 'userbot:silent';
ALTER TABLE scripts ADD COLUMN shadow_mode INTEGER NOT NULL DEFAULT 0;
ALTER TABLE scripts ADD COLUMN active_confirmed_at TEXT;
ALTER TABLE scripts ADD COLUMN rate_limit_per_hour INTEGER NOT NULL DEFAULT 30;
ALTER TABLE scripts ADD COLUMN cooldown_secs INTEGER NOT NULL DEFAULT 5;

-- Migrate any pre-existing scripts that require send_message/react to userbot:active in shadow mode
-- (safe default respecting elevated safeguards until explicitly promoted or migrated to bot:<alias>)
UPDATE scripts
SET runner = 'userbot:active',
    shadow_mode = 1
WHERE capabilities_json LIKE '%send_message%'
   OR capabilities_json LIKE '%react%';

CREATE INDEX IF NOT EXISTS idx_scripts_name_lower ON scripts (LOWER(name));
CREATE INDEX IF NOT EXISTS idx_scripts_runner ON scripts (runner, status);

-- Proposal v2 metadata (target runner, originating command msg, Tier 1 sanitized samples)
ALTER TABLE proposals ADD COLUMN target_runner TEXT NOT NULL DEFAULT 'userbot:silent';
ALTER TABLE proposals ADD COLUMN origin_msg_id INTEGER;
ALTER TABLE proposals ADD COLUMN sanitized_context_json TEXT;
ALTER TABLE proposals ADD COLUMN control_topic_id INTEGER;

-- Worker Bot Pool (bot:<alias>)
CREATE TABLE IF NOT EXISTS worker_bots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alias TEXT NOT NULL UNIQUE,
    token TEXT NOT NULL,
    bot_user_id INTEGER,
    username TEXT,
    display_name TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'stopped',
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Control Bot threaded DM topics (6 dedicated owner topics)
CREATE TABLE IF NOT EXISTS control_bot_topics (
    topic_key TEXT PRIMARY KEY,
    thread_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Shadow mode diverted outputs (for userbot:active shadow-first default & .script shadow)
CREATE TABLE IF NOT EXISTS shadow_outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    script_id INTEGER NOT NULL,
    run_id INTEGER,
    chat_id INTEGER NOT NULL,
    thread_id INTEGER,
    action_kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (script_id) REFERENCES scripts (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_shadow_outputs_script_time
    ON shadow_outputs (script_id, id DESC);

-- Pending owner confirmations in Control Bot (2-step userbot:active activation, runner migration, .script del data delete)
CREATE TABLE IF NOT EXISTS pending_confirmations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    script_id INTEGER NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    control_msg_id INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (script_id) REFERENCES scripts (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pending_confirmations_status
    ON pending_confirmations (status, id DESC);
