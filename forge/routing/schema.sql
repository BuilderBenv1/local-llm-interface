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

-- ===========================================================================
-- Capability-gap discovery: notice what no engine can do well, look for
-- candidates, benchmark them in staging, and PROPOSE - never silently adopt.
-- All new tables (no ALTERs), so re-running this file migrates an existing
-- database in place.
-- ===========================================================================

-- A gap is an event: the router was asked for work nothing could take, or
-- nothing could take well. Append-only - a gap that later closes is closed
-- by the discovery_candidates/promotions that answer it, not by editing
-- history. Deduplication happens at insert time (see store.record_gap).
CREATE TABLE IF NOT EXISTS capability_gaps (
    gap_id         TEXT PRIMARY KEY,
    task_type      TEXT NOT NULL REFERENCES task_types (name),
    reason         TEXT NOT NULL
                   CHECK (reason IN ('no_eligible_engine', 'below_threshold')),
    complexity     REAL NOT NULL DEFAULT 0.5,
    context_tokens INTEGER NOT NULL DEFAULT 0,
    detail         TEXT NOT NULL DEFAULT '',   -- JSON: exclusions or scores
    created_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_gaps_task ON capability_gaps (task_type, created_at);

-- What a discovery scan found, one row per repo considered - including the
-- rejected ones, with the reason, because "we looked and said no" is as much
-- a part of the record as "we staged it". rank_score orders the shortlist
-- and nothing else: popularity is a candidate filter, never a trust signal.
-- Trust comes from the local benchmark in evaluation_log.
CREATE TABLE IF NOT EXISTS discovery_candidates (
    candidate_id   TEXT PRIMARY KEY,
    gap_id         TEXT REFERENCES capability_gaps (gap_id),   -- NULL: scheduled scan
    task_type      TEXT NOT NULL REFERENCES task_types (name),
    repo_id        TEXT NOT NULL,
    license        TEXT NOT NULL DEFAULT '',
    format         TEXT NOT NULL DEFAULT '',   -- 'gguf' | 'safetensors'
    pick           TEXT NOT NULL DEFAULT '',   -- quant label or file selection
    size_gb        REAL,
    downloads      INTEGER NOT NULL DEFAULT 0,
    likes          INTEGER NOT NULL DEFAULT 0,
    updated        TEXT NOT NULL DEFAULT '',
    has_benchmarks INTEGER NOT NULL DEFAULT 0 CHECK (has_benchmarks IN (0, 1)),
    rank_score     REAL NOT NULL DEFAULT 0,
    status         TEXT NOT NULL DEFAULT 'shortlisted'
                   CHECK (status IN ('shortlisted', 'rejected', 'staged')),
    reject_reason  TEXT NOT NULL DEFAULT '',
    created_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_candidates_task
    ON discovery_candidates (task_type, created_at);

-- A candidate that was actually downloaded, into the staging area and under
-- a staged-only tag - never the live engine table. Lifecycle rows, mutable:
-- staged -> evaluated -> proposed -> promoted | rejected | discarded.
CREATE TABLE IF NOT EXISTS staged_models (
    staged_id    TEXT PRIMARY KEY,
    candidate_id TEXT REFERENCES discovery_candidates (candidate_id),
    repo_id      TEXT NOT NULL,
    task_type    TEXT NOT NULL REFERENCES task_types (name),
    ollama_tag   TEXT NOT NULL DEFAULT '',    -- forge-staged/<slug>
    path         TEXT NOT NULL DEFAULT '',    -- staging directory on disk
    size_gb      REAL,
    license      TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'staged'
                 CHECK (status IN ('staged', 'evaluated', 'proposed',
                                   'promoted', 'rejected', 'discarded')),
    note         TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Benchmark results, append-only, for staged candidates AND active engines
-- alike - a comparison is only honest when both sides ran the same suite on
-- the same box. `phase` says which side a row belongs to. Exactly one of
-- engine_id / staged_id is set.
CREATE TABLE IF NOT EXISTS evaluation_log (
    eval_id    TEXT PRIMARY KEY,
    engine_id  TEXT REFERENCES engines (engine_id),
    staged_id  TEXT REFERENCES staged_models (staged_id),
    phase      TEXT NOT NULL CHECK (phase IN ('staged', 'active')),
    task_type  TEXT NOT NULL REFERENCES task_types (name),
    suite      TEXT NOT NULL DEFAULT '',
    case_id    TEXT NOT NULL DEFAULT '',
    score      REAL NOT NULL CHECK (score >= 0 AND score <= 1),
    output_sample TEXT NOT NULL DEFAULT '',
    latency_ms REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK ((engine_id IS NULL) <> (staged_id IS NULL))
);

CREATE INDEX IF NOT EXISTS idx_eval_subject
    ON evaluation_log (task_type, phase, engine_id, staged_id);

-- A staged model that beat the active baseline by the configured margin
-- becomes a proposal - a record a person approves or declines. It is never
-- acted on automatically unless autonomous_promotion is switched on, which
-- is for sandbox contexts and ships off.
CREATE TABLE IF NOT EXISTS promotion_proposals (
    proposal_id        TEXT PRIMARY KEY,
    staged_id          TEXT NOT NULL REFERENCES staged_models (staged_id),
    task_type          TEXT NOT NULL REFERENCES task_types (name),
    staged_score       REAL NOT NULL,
    baseline_engine_id TEXT REFERENCES engines (engine_id),  -- NULL: gap had no engine at all
    baseline_score     REAL,
    delta              REAL NOT NULL,
    license            TEXT NOT NULL DEFAULT '',
    size_gb            REAL,
    status             TEXT NOT NULL DEFAULT 'open'
                       CHECK (status IN ('open', 'approved', 'declined')),
    decided_by         TEXT NOT NULL DEFAULT '',   -- 'cli' | 'auto'
    decided_at         TEXT,
    note               TEXT NOT NULL DEFAULT '',
    created_at         TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- The license allow-list. DEFAULT DENY: a repo whose license tag is not a
-- row here is rejected, no license tag included. Widening the list is an
-- INSERT, and a deliberate act.
CREATE TABLE IF NOT EXISTS allowed_licenses (
    license TEXT PRIMARY KEY,
    note    TEXT NOT NULL DEFAULT ''
);

-- Append-only enforcement for the two log tables.
CREATE TRIGGER IF NOT EXISTS gaps_no_update
BEFORE UPDATE ON capability_gaps
BEGIN SELECT RAISE(ABORT, 'capability_gaps is append-only'); END;

CREATE TRIGGER IF NOT EXISTS gaps_no_delete
BEFORE DELETE ON capability_gaps
BEGIN SELECT RAISE(ABORT, 'capability_gaps is append-only'); END;

CREATE TRIGGER IF NOT EXISTS eval_no_update
BEFORE UPDATE ON evaluation_log
BEGIN SELECT RAISE(ABORT, 'evaluation_log is append-only'); END;

CREATE TRIGGER IF NOT EXISTS eval_no_delete
BEFORE DELETE ON evaluation_log
BEGIN SELECT RAISE(ABORT, 'evaluation_log is append-only'); END;

INSERT OR IGNORE INTO allowed_licenses (license, note) VALUES
    ('apache-2.0',   'permissive'),
    ('mit',          'permissive'),
    ('bsd-2-clause', 'permissive'),
    ('bsd-3-clause', 'permissive'),
    ('cc0-1.0',      'public domain'),
    ('cc-by-4.0',    'attribution');

-- ===========================================================================
-- Mixture-of-Agents virtual engines: a facade in the fleet.
-- ===========================================================================

-- One row per mixture. The engine the rest of Forge sees is 'moa:' || name,
-- registered by seed.sync with adapter 'moa' like any other engine - the
-- orchestrator never learns there is a committee behind it. Single
-- proposer->aggregator layer only: a member that is itself a mixture is
-- refused at insert time by the store.
CREATE TABLE IF NOT EXISTS moa_configs (
    name             TEXT PRIMARY KEY,      -- engine id is 'moa:' || name
    reference_models TEXT NOT NULL,         -- JSON list of member model ids
    aggregator       TEXT NOT NULL,         -- the model that synthesises
    template         TEXT NOT NULL,         -- must contain {candidates}
    max_parallel     INTEGER NOT NULL DEFAULT 3 CHECK (max_parallel >= 1),
    created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Every model call a mixture makes, append-only. group_id ties one
-- invocation's rows together (N references + 1 aggregator), which is what
-- makes the mixture's true cost comparable against a single-model run.
CREATE TABLE IF NOT EXISTS moa_calls (
    call_id      TEXT PRIMARY KEY,
    group_id     TEXT NOT NULL,
    moa          TEXT NOT NULL,             -- 'moa:<name>'
    role         TEXT NOT NULL CHECK (role IN ('reference', 'aggregator')),
    model        TEXT NOT NULL,
    ok           INTEGER NOT NULL CHECK (ok IN (0, 1)),
    tokens_in    INTEGER,
    tokens_out   INTEGER,
    cost         REAL,                      -- USD where the transport says
    latency_ms   REAL,
    error        TEXT NOT NULL DEFAULT '',
    requested_by TEXT NOT NULL DEFAULT '',  -- chat id / run id
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_moa_calls_group ON moa_calls (group_id);
CREATE INDEX IF NOT EXISTS idx_moa_calls_moa ON moa_calls (moa, created_at);

CREATE TRIGGER IF NOT EXISTS moa_calls_no_update
BEFORE UPDATE ON moa_calls
BEGIN SELECT RAISE(ABORT, 'moa_calls is append-only'); END;

CREATE TRIGGER IF NOT EXISTS moa_calls_no_delete
BEFORE DELETE ON moa_calls
BEGIN SELECT RAISE(ABORT, 'moa_calls is append-only'); END;

-- ===========================================================================
-- Operator overrides: metadata patching that is applied LAST.
-- ===========================================================================

-- One row per patched engine. Discovered and catalogue metadata is a guess
-- made by code - a vendor card overstates a context window, /api/show lies
-- about a capability - while a row here is a decision made by a person, so
-- wherever both exist the row wins. It wins structurally, not by call
-- ordering: patches are applied at read time inside RoutingStore.engines(),
-- the one path every reader takes, so no seed, sweep or promotion can write
-- around them. NULL means "this field is not overridden". Deliberately no
-- foreign key to engines: a patch may be written before the model it patches
-- is discovered, and must still win the day the model lands.
CREATE TABLE IF NOT EXISTS model_overrides (
    engine_id         TEXT PRIMARY KEY,
    context_window    INTEGER CHECK (context_window    IS NULL OR context_window    > 0),
    max_output_tokens INTEGER CHECK (max_output_tokens IS NULL OR max_output_tokens > 0),
    supports_tools    INTEGER CHECK (supports_tools    IS NULL OR supports_tools    IN (0, 1)),
    supports_thinking INTEGER CHECK (supports_thinking IS NULL OR supports_thinking IN (0, 1)),
    cost_in_per_mtok  REAL    CHECK (cost_in_per_mtok  IS NULL OR cost_in_per_mtok  >= 0),
    cost_out_per_mtok REAL    CHECK (cost_out_per_mtok IS NULL OR cost_out_per_mtok >= 0),
    cost_per_call     REAL    CHECK (cost_per_call     IS NULL OR cost_per_call     >= 0),
    note              TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at        TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

INSERT OR IGNORE INTO routing_config (name, value, description) VALUES
    ('gap_quality_threshold',  0.35, 'Best eligible score below this logs a below_threshold capability gap (the task still routes).'),
    ('gap_dedup_minutes',      60,   'A gap identical in task type and reason within this window is not logged again.'),
    ('staging_disk_budget_gb', 30,   'Total disk the staging area may hold. Checked against reported file sizes BEFORE any download.'),
    ('discovery_shortlist',    5,    'How many top-ranked candidates a scan shortlists.'),
    ('promotion_margin',       0.08, 'A staged model must beat the active baseline mean benchmark score by this much to earn a proposal.'),
    ('autonomous_promotion',   0,    'DANGER: 1 auto-approves and promotes winning proposals. Sandbox / non-client-facing contexts only. Ships off.');
