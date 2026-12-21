-- Persist LLM chain-of-thought (CoT) reasoning and step-by-step build/harness logs
-- for proposals, script synthesis, self-repairs, and runtime error fixes.

CREATE TABLE IF NOT EXISTS build_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_kind TEXT NOT NULL,
    entity_id INTEGER,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_text TEXT NOT NULL DEFAULT '',
    log_text TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_build_traces_entity
    ON build_traces (entity_kind, entity_id, id DESC);

CREATE INDEX IF NOT EXISTS idx_build_traces_recent
    ON build_traces (id DESC);
