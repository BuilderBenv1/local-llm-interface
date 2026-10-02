-- 002: the no-model route.
--
-- response_cache holds answers worth reusing. An entry is only served while
-- the execution that produced it is 'accepted' in the ledger - so a cached
-- answer that a user later regenerated stops being served, without anyone
-- having to invalidate it.
--
-- executions.source_id says where an avoided call's answer came from: the
-- execution a cache hit reused. NULL for model calls, code and classifiers.

-- Several answers can share a key (the same question asked twice before
-- either was judged); each is its own row, and the newest accepted one wins.
-- A later, unjudged answer must never displace an accepted one.
CREATE TABLE IF NOT EXISTS response_cache (
    key            TEXT NOT NULL,            -- sha256 of normalised request + prompt_version
    prompt_version TEXT,
    task_type      TEXT NOT NULL,
    response       TEXT NOT NULL,
    execution_id   TEXT NOT NULL,            -- the call that produced it
    created_at     TEXT NOT NULL,
    expires_at     TEXT NOT NULL,
    PRIMARY KEY (key, execution_id)
);

CREATE INDEX IF NOT EXISTS idx_cache_expiry ON response_cache (expires_at);

ALTER TABLE executions ADD COLUMN source_id TEXT;
