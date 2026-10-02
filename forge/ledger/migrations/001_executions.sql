-- 001: the execution ledger.
--
-- One row per model call, and (from 002) one per call that was avoided. It
-- is the thing every cost, savings and routing report reads from, so it
-- records what happened and nothing it cannot measure: no quality scores,
-- only coarse outcomes that are set from real signals.
--
-- Portable SQL, same convention as forge/routing/schema.sql: TEXT ids made in
-- the application, ISO-8601 UTC timestamps as TEXT, REAL money in USD.

CREATE TABLE IF NOT EXISTS executions (
    id               TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,              -- ISO-8601 UTC, call start
    session_id       TEXT,                       -- chat id, run id, or 'discover'
    -- No REFERENCES: rows are written when a call finishes, and in a
    -- parallel map a sub-step can finish before its parent does.
    parent_id        TEXT,
    task_type        TEXT NOT NULL DEFAULT 'unknown',
    route_kind       TEXT NOT NULL DEFAULT 'model'
                     CHECK (route_kind IN ('model', 'cache', 'code', 'classifier')),
    engine           TEXT,                       -- ollama | claude | kimi | (none)
    model            TEXT,
    tier             TEXT,
    prompt_version   TEXT,
    context_strategy TEXT,
    input_tokens     INTEGER,                    -- NULL = the engine did not say
    output_tokens    INTEGER,
    cost_usd         REAL,                       -- NULL = unknown, never guessed
    ttft_ms          REAL,
    total_ms         REAL,
    outcome          TEXT NOT NULL DEFAULT 'unknown'
                     CHECK (outcome IN ('accepted', 'retried', 'escalated',
                                        'failed', 'unknown')),
    outcome_at       TEXT,
    done_reason      TEXT,
    error            TEXT
);

CREATE INDEX IF NOT EXISTS idx_exec_created ON executions (created_at);
CREATE INDEX IF NOT EXISTS idx_exec_parent  ON executions (parent_id);
CREATE INDEX IF NOT EXISTS idx_exec_session ON executions (session_id);
CREATE INDEX IF NOT EXISTS idx_exec_task    ON executions (task_type, created_at);
