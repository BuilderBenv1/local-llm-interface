-- 005: savings baselines.
--
-- A baseline is what a task type is compared against in a savings report:
--   kind 'model'   "what if every task had gone to this model" - the same
--                  token counts repriced at that model's list rates. Always
--                  an estimate, and reported as one.
--   kind 'period'  "what it cost per task before the change" - the measured
--                  cost per task over a fixed date range.
--
-- Pinning a new baseline for a task type retires the old one rather than
-- overwriting it, so a report sent to a client can always be traced back to
-- the baseline it was computed against.
CREATE TABLE IF NOT EXISTS baselines (
    id            TEXT PRIMARY KEY,
    task_type     TEXT NOT NULL,
    kind          TEXT NOT NULL CHECK (kind IN ('model', 'period')),
    model         TEXT,                     -- kind 'model': a key in the rate card
    period_start  TEXT,                     -- kind 'period': inclusive YYYY-MM-DD
    period_end    TEXT,
    note          TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    retired_at    TEXT,
    CHECK (kind <> 'model'  OR model IS NOT NULL),
    CHECK (kind <> 'period' OR (period_start IS NOT NULL AND period_end IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS idx_baselines_active ON baselines (task_type, retired_at);
