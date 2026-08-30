-- Engine capability profiles and routing history.
--
-- This file is the single source of truth for what can run a task. Routing
-- code queries these tables and NEVER names a specific engine or model:
-- adding an engine is an INSERT, retiring one is an UPDATE of `status`.
-- Nothing here is ever DELETEd - the decision and outcome tables reference
-- engines, and an audit trail that loses its subject is not an audit trail.
--
-- Dialect: portable SQL that runs unchanged on SQLite and Postgres, which is
-- why ids are application-generated TEXT rather than SERIAL/AUTOINCREMENT and
-- booleans are 0/1 INTEGERs. The append-only triggers at the bottom are the
-- one SQLite-specific section; docs/routing.md carries the Postgres
-- equivalent. There is no Postgres in this repo today (checked, 2026-08-30),
-- so the shipped store runs this on SQLite at ~/.forge/routing.db.

-- ---------------------------------------------------------------------------
-- The task vocabulary is data, not an enum baked into a CHECK constraint,
-- so a new kind of work is an INSERT here rather than a schema migration.
CREATE TABLE IF NOT EXISTS task_types (
    name        TEXT PRIMARY KEY,
    description TEXT NOT NULL DEFAULT ''
);

-- ---------------------------------------------------------------------------
-- One row per routable engine. `engine_id` uses the runtime's existing model
-- identifier convention (forge/chat.py dispatch): a bare name is a local
-- Ollama model, 'claude:<alias>' and 'kimi:<alias>' are the hosted CLIs.
-- `adapter` names the transport that executes the row - the only coupling to
-- code, because a new *transport* genuinely needs code, while a new *model*
-- on an existing transport is just a row.
CREATE TABLE IF NOT EXISTS engines (
    engine_id         TEXT PRIMARY KEY,
    label             TEXT NOT NULL DEFAULT '',
    adapter           TEXT NOT NULL,
    context_window    INTEGER NOT NULL CHECK (context_window > 0),
    max_output_tokens INTEGER,          -- NULL = unknown / engine-managed
    supports_tools    INTEGER NOT NULL DEFAULT 0 CHECK (supports_tools IN (0, 1)),
    supports_thinking INTEGER NOT NULL DEFAULT 0 CHECK (supports_thinking IN (0, 1)),
    -- Cost. NULL means unknown (scored neutrally); 0 means genuinely free
    -- (a local model's marginal cost). Hosted subscription engines are
    -- seeded NULL rather than 0 so they never look cheaper than local.
    cost_in_per_mtok  REAL CHECK (cost_in_per_mtok  IS NULL OR cost_in_per_mtok  >= 0),
    cost_out_per_mtok REAL CHECK (cost_out_per_mtok IS NULL OR cost_out_per_mtok >= 0),
    cost_per_call     REAL CHECK (cost_per_call     IS NULL OR cost_per_call     >= 0),
    -- Latency character. Seeded estimates; the router prefers what it has
    -- actually observed in routing_outcomes over these.
    latency_first_ms  REAL CHECK (latency_first_ms IS NULL OR latency_first_ms >= 0),
    tokens_per_second REAL CHECK (tokens_per_second IS NULL OR tokens_per_second > 0),
    -- Lifecycle. 'disabled' is temporary (not installed right now, engine
    -- down); 'deprecated' is permanent retirement. Neither is a DELETE, so
    -- every historical decision keeps a valid subject.
    status            TEXT NOT NULL DEFAULT 'enabled'
                      CHECK (status IN ('enabled', 'disabled', 'deprecated')),
    replaced_by       TEXT REFERENCES engines (engine_id),
    notes             TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at        TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    deprecated_at     TEXT
);

-- ---------------------------------------------------------------------------
-- Prior belief about how good an engine is at a kind of work, 0..1.
-- This is the *seed*; what the engine has actually done lives in
-- routing_outcomes and outweighs the prior as evidence accumulates.
-- A missing row means "no opinion" and scores at the configured default.
CREATE TABLE IF NOT EXISTS engine_capabilities (
    engine_id  TEXT NOT NULL REFERENCES engines (engine_id),
    task_type  TEXT NOT NULL REFERENCES task_types (name),
    prior      REAL NOT NULL DEFAULT 0.5 CHECK (prior >= 0 AND prior <= 1),
    note       TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (engine_id, task_type)
);

-- ---------------------------------------------------------------------------
-- The scoring recipe, as data. Changing how routing trades reliability
-- against cost is an UPDATE here, never a code edit. `complexity_bias`
-- scales a weight with task complexity c in [0,1]:
--     effective = weight * max(0, 1 + complexity_bias * (2c - 1))
-- so a positive bias makes a signal matter more for hard tasks and less for
-- easy ones, and vice versa. The formula is documented in docs/routing.md.
CREATE TABLE IF NOT EXISTS routing_weights (
    name            TEXT PRIMARY KEY,
    weight          REAL NOT NULL CHECK (weight >= 0),
    complexity_bias REAL NOT NULL DEFAULT 0,
    description     TEXT NOT NULL DEFAULT ''
);

-- Scalar knobs for the same recipe.
CREATE TABLE IF NOT EXISTS routing_config (
    name        TEXT PRIMARY KEY,
    value       REAL NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);

-- ---------------------------------------------------------------------------
-- Every routing decision, append-only: what was asked for, who was eligible,
-- who won and why. `breakdown` holds the full per-candidate scoring as JSON
-- text so a decision can be explained after the fact.
CREATE TABLE IF NOT EXISTS routing_decisions (
    decision_id    TEXT PRIMARY KEY,
    task_type      TEXT NOT NULL REFERENCES task_types (name),
    complexity     REAL NOT NULL CHECK (complexity >= 0 AND complexity <= 1),
    context_tokens INTEGER NOT NULL CHECK (context_tokens > 0),
    engine_id      TEXT NOT NULL REFERENCES engines (engine_id),
    score          REAL NOT NULL,
    breakdown      TEXT NOT NULL DEFAULT '{}',
    requested_by   TEXT NOT NULL DEFAULT '',   -- run id / node id / chat id
    created_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------------------------
-- What actually happened, append-only. This is the failure-mode log the
-- routing quality feeds on: reliability per (engine, task_type) is computed
-- from these rows, so every recorded failure moves future routing away from
-- the engine that produced it. Never a static field, never updated in place.
CREATE TABLE IF NOT EXISTS routing_outcomes (
    outcome_id   TEXT PRIMARY KEY,
    decision_id  TEXT REFERENCES routing_decisions (decision_id),
    engine_id    TEXT NOT NULL REFERENCES engines (engine_id),
    task_type    TEXT NOT NULL REFERENCES task_types (name),
    ok           INTEGER NOT NULL CHECK (ok IN (0, 1)),
    quality      REAL CHECK (quality IS NULL OR (quality >= 0 AND quality <= 1)),
    failure_kind TEXT NOT NULL DEFAULT '',    -- 'truncated', 'unavailable', ...
    detail       TEXT NOT NULL DEFAULT '',
    latency_ms   REAL,
    tokens_in    INTEGER,
    tokens_out   INTEGER,
    cost         REAL,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_outcomes_engine_task
    ON routing_outcomes (engine_id, task_type);
CREATE INDEX IF NOT EXISTS idx_decisions_engine
    ON routing_decisions (engine_id);

-- ---------------------------------------------------------------------------
-- Read models over the log.
CREATE VIEW IF NOT EXISTS engine_reliability AS
SELECT engine_id,
       task_type,
       COUNT(*)                                        AS attempts,
       SUM(ok)                                         AS successes,
       AVG(COALESCE(quality, ok))                      AS observed,
       MAX(created_at)                                 AS last_seen
FROM routing_outcomes
GROUP BY engine_id, task_type;

CREATE VIEW IF NOT EXISTS engine_failure_modes AS
SELECT engine_id,
       task_type,
       failure_kind,
       COUNT(*)        AS occurrences,
       MAX(created_at) AS last_seen
FROM routing_outcomes
WHERE ok = 0
GROUP BY engine_id, task_type, failure_kind;

-- ---------------------------------------------------------------------------
-- Append-only, enforced. (SQLite trigger syntax; the Postgres equivalent -
-- a trigger function raising an exception - is in docs/routing.md.)
CREATE TRIGGER IF NOT EXISTS outcomes_no_update
BEFORE UPDATE ON routing_outcomes
BEGIN
    SELECT RAISE(ABORT, 'routing_outcomes is append-only');
END;

CREATE TRIGGER IF NOT EXISTS outcomes_no_delete
BEFORE DELETE ON routing_outcomes
BEGIN
    SELECT RAISE(ABORT, 'routing_outcomes is append-only');
END;

CREATE TRIGGER IF NOT EXISTS decisions_no_update
BEFORE UPDATE ON routing_decisions
BEGIN
    SELECT RAISE(ABORT, 'routing_decisions is append-only');
END;

CREATE TRIGGER IF NOT EXISTS decisions_no_delete
BEFORE DELETE ON routing_decisions
BEGIN
    SELECT RAISE(ABORT, 'routing_decisions is append-only');
END;

-- Engines are retired, never removed.
CREATE TRIGGER IF NOT EXISTS engines_no_delete
BEFORE DELETE ON engines
BEGIN
    SELECT RAISE(ABORT, 'engines are deprecated, never deleted - history references them');
END;

-- ---------------------------------------------------------------------------
-- Seeds. INSERT-if-absent so re-running this file never clobbers tuning.
-- (SQLite: INSERT OR IGNORE. Postgres: change to ON CONFLICT DO NOTHING.)
INSERT OR IGNORE INTO task_types (name, description) VALUES
    ('coding',        'Writing, editing and fixing code; running tests'),
    ('reasoning',     'Planning, review, analysis, multi-step thought'),
    ('tool_calling',  'Work whose quality is dominated by reliable tool use'),
    ('long_context',  'Retrieval and synthesis over large inputs'),
    ('writing',       'Prose to a structure'),
    ('summarisation', 'Compression without loss of what matters'),
    ('general',       'Anything not covered above');

INSERT OR IGNORE INTO routing_weights (name, weight, complexity_bias, description) VALUES
    ('reliability', 1.00,  0.6, 'Blend of capability prior and observed outcomes for this task type. Matters most on hard tasks.'),
    ('cost',        0.50, -0.7, 'Cheaper is better; nearly decisive for easy tasks, nearly ignored for hard ones.'),
    ('latency',     0.35, -0.5, 'Faster is better; same shape as cost.'),
    ('headroom',    0.25,  0.2, 'Comfortable context fit beats a squeeze, slightly more so when the task is hard.');

INSERT OR IGNORE INTO routing_config (name, value, description) VALUES
    ('smoothing_k',    6,    'Pseudo-observations behind the capability prior. Higher = slower to move on evidence.'),
    ('default_prior',  0.5,  'Capability score used when no engine_capabilities row exists.'),
    ('cost_scale',     0.05, 'USD per call at which the cost score halves.'),
    ('latency_scale',  8000, 'Milliseconds at which the latency score halves.'),
    ('outcome_window', 200,  'Most recent outcomes per (engine, task) consulted for reliability and latency.');
