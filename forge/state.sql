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

-- ---------------------------------------------------------------------------
-- Scheduled jobs: a workflow run on a clock, with what it needs to LEARN
-- between runs. Timestamps for the schedule itself are REAL epoch seconds
-- (the runtime's convention for instants it computes with - see
-- RunState.started_at); the audit columns stay database time like every
-- other table. Exactly one of every_seconds / at_time is the schedule.
CREATE TABLE IF NOT EXISTS scheduled_jobs (
    job_id        TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    workflow_id   TEXT NOT NULL,             -- yaml stem in ./workflows
    inputs        TEXT NOT NULL DEFAULT '{}',-- JSON: fixed run inputs
    model         TEXT NOT NULL DEFAULT '',  -- '' default pick, 'auto' routed
    every_seconds INTEGER CHECK (every_seconds IS NULL OR every_seconds >= 30),
    at_time       TEXT,                      -- 'HH:MM', daily, local time
    continuity    INTEGER NOT NULL DEFAULT 0 CHECK (continuity IN (0, 1)),
    monitor       INTEGER NOT NULL DEFAULT 0 CHECK (monitor IN (0, 1)),
    memory        TEXT NOT NULL DEFAULT '{}',-- JSON object, agent-updatable
    notepad       TEXT NOT NULL DEFAULT '',  -- freeform, append-only
    last_hash     TEXT NOT NULL DEFAULT '',  -- monitor: hash last REPORTED
    enabled       INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    last_run_at   REAL,
    next_run_at   REAL,
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK ((every_seconds IS NULL) <> (at_time IS NULL))
);

-- One row per attempt, including runs skipped as no-change and runs that
-- failed before the harness even started (error says why).
CREATE TABLE IF NOT EXISTS job_runs (
    job_run_id    TEXT PRIMARY KEY,
    job_id        TEXT NOT NULL REFERENCES scheduled_jobs (job_id),
    run_id        TEXT NOT NULL DEFAULT '',  -- harness run directory, if any
    status        TEXT NOT NULL DEFAULT 'running'
                  CHECK (status IN ('running', 'done', 'failed', 'stopped',
                                    'no_change')),
    final_output  TEXT NOT NULL DEFAULT '',  -- what continuity injects next
    observed_hash TEXT NOT NULL DEFAULT '',
    error         TEXT NOT NULL DEFAULT '',
    started_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ended_at      TEXT
);

CREATE INDEX IF NOT EXISTS idx_job_runs_job ON job_runs (job_id, started_at);

-- ---------------------------------------------------------------------------
-- Delegated children: one row per subagent an orchestrating agent spawned.
-- The live handle (steer queue, stop flag, asyncio task) is in-process on
-- the Runner; this table is the durable registry - status, output, token
-- cost - and is what list_children and the API read after the fact.
-- 'invalid' means the child finished but its output failed the declared
-- output_schema even after the one retry.
CREATE TABLE IF NOT EXISTS children (
    child_id      TEXT PRIMARY KEY,
    parent_run_id TEXT NOT NULL,
    agent         TEXT NOT NULL,
    task          TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'running'
                  CHECK (status IN ('running', 'done', 'failed', 'stopped',
                                    'invalid')),
    output        TEXT NOT NULL DEFAULT '',
    error         TEXT NOT NULL DEFAULT '',
    tokens_in     INTEGER NOT NULL DEFAULT 0,
    tokens_out    INTEGER NOT NULL DEFAULT 0,
    started_at    REAL NOT NULL,
    ended_at      REAL
);

CREATE INDEX IF NOT EXISTS idx_children_parent
    ON children (parent_run_id, started_at);

-- ---------------------------------------------------------------------------
-- Peer messages between agent handles. Persistence first, then delivery:
-- a row exists the moment peer_send returns, and delivered_at is set when
-- the message is injected into a run of the addressed agent - never before.
-- An agent's canonical thread is every row it sent or received, so a
-- message and its reply land in both participants' threads by construction.
CREATE TABLE IF NOT EXISTS peer_messages (
    msg_id       TEXT PRIMARY KEY,
    from_agent   TEXT NOT NULL,
    to_agent     TEXT NOT NULL,
    body         TEXT NOT NULL,
    in_reply_to  TEXT REFERENCES peer_messages (msg_id),
    run_id       TEXT NOT NULL DEFAULT '',   -- the sender's run
    delivered_at TEXT,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_peer_inbox
    ON peer_messages (to_agent, delivered_at);
CREATE INDEX IF NOT EXISTS idx_peer_from
    ON peer_messages (from_agent, created_at);
