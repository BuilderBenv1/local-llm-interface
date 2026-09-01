-- Shared operational state for Forge: everything that needs durable rows and
-- is not routing history. Protected-write approvals live here now; spilled
-- tool results, scheduled jobs, delegated children and peer messages join as
-- their features land.
--
-- Dialect rules are the same as routing/schema.sql and for the same reason:
-- portable SQL that runs unchanged on SQLite and Postgres - ids are
-- application-generated TEXT, booleans are 0/1 INTEGERs, and the DDL is
-- idempotent so opening the store migrates an existing database in place.
-- There is no Postgres in this repo today; this runs on SQLite at
-- ~/.forge/state.db.

-- ---------------------------------------------------------------------------
-- Agent-proposed writes to protected material, awaiting a person. The write
-- was intercepted BEFORE touching the file: `proposed` is the full content
-- the file would have had, `diff` is that content against what existed at
-- proposal time. Approval writes `proposed` as it was queued.
CREATE TABLE IF NOT EXISTS pending_writes (
    write_id     TEXT PRIMARY KEY,
    path         TEXT NOT NULL,             -- resolved absolute target
    display_path TEXT NOT NULL DEFAULT '',  -- the path as the agent asked
    reason       TEXT NOT NULL DEFAULT '',  -- which protected area matched
    tool         TEXT NOT NULL DEFAULT '',  -- write_file | edit_file
    proposed     TEXT NOT NULL,
    diff         TEXT NOT NULL DEFAULT '',
    requested_by TEXT NOT NULL DEFAULT '',  -- run id / chat id
    status       TEXT NOT NULL DEFAULT 'open'
                 CHECK (status IN ('open', 'approved', 'rejected')),
    decided_by   TEXT NOT NULL DEFAULT '',  -- 'cli' | 'ui'
    decided_at   TEXT,
    note         TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_pending_writes_status
    ON pending_writes (status, created_at);

-- ---------------------------------------------------------------------------
-- Scalar knobs, mirroring routing_config: changing behaviour is an UPDATE
-- here, never a code edit.
CREATE TABLE IF NOT EXISTS state_config (
    name        TEXT PRIMARY KEY,
    value       REAL NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);

-- ---------------------------------------------------------------------------
-- Tool results too large for context, stored whole. Context gets a stub with
-- the id and head/tail excerpts; the fetch_stored_result tool pages through
-- the full text from here. Nothing is ever silently thrown away.
CREATE TABLE IF NOT EXISTS stored_results (
    result_id  TEXT PRIMARY KEY,
    run_id     TEXT NOT NULL DEFAULT '',   -- run / chat the result belongs to
    tool       TEXT NOT NULL DEFAULT '',
    size       INTEGER NOT NULL,           -- characters, = length(content)
    content    TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_stored_results_run
    ON stored_results (run_id, created_at);

INSERT OR IGNORE INTO state_config (name, value, description) VALUES
    ('spill_threshold', 20000, 'Characters above which a tool result is stored whole and replaced in context by a stub with head/tail excerpts. Tune to the model context window; values under 2000 are treated as 2000.');
