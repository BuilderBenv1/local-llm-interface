-- 004: cost per task.
--
-- A task is a root execution (no parent) plus every descendant, followed
-- down the parent_id chain to any depth. task_members lists them; task_costs
-- rolls each task up into one row: what it cost, how long its calls took,
-- how many calls it made and how many it avoided, and how it ended.
--
-- Notes on the numbers, because they get quoted:
--   cost_usd            SUM over known costs. unknown_cost_calls > 0 means the
--                       total is a floor, not a figure (Kimi reports no cost).
--   latency_ms          sum of the calls' own durations - model time, not wall
--                       clock, so tool runs between calls are not in it.
--   final_outcome       the outcome of the task's last execution: the answer
--                       the user actually saw.
--   route               the root's route: engine:model for a model call,
--                       otherwise cache / code / classifier.

CREATE VIEW IF NOT EXISTS task_members AS
WITH RECURSIVE tree (root_id, id) AS (
    SELECT id, id FROM executions WHERE parent_id IS NULL
    UNION ALL
    SELECT tree.root_id, e.id
    FROM executions e JOIN tree ON e.parent_id = tree.id
)
SELECT root_id, id FROM tree;

-- Built in one pass: members carries each execution with its root, and the
-- final outcome is picked by a window over that, not a subquery per task
-- (which re-walks the tree for every row and goes quadratic).
CREATE VIEW IF NOT EXISTS task_costs AS
WITH members AS (
    SELECT m.root_id, e.*
    FROM task_members m JOIN executions e ON e.id = m.id
),
last AS (
    SELECT root_id, outcome,
           ROW_NUMBER() OVER (PARTITION BY root_id
                              ORDER BY created_at DESC, id DESC) AS rn
    FROM members
)
SELECT
    r.id                                   AS task_id,
    r.created_at                           AS created_at,
    r.session_id                           AS session_id,
    r.task_type                            AS task_type,
    r.route_kind                           AS route_kind,
    CASE WHEN r.route_kind = 'model'
         THEN COALESCE(r.engine, '?') || ':' || COALESCE(r.model, '?')
         ELSE r.route_kind END             AS route,
    COUNT(*)                               AS executions,
    SUM(m.route_kind = 'model')            AS model_calls,
    SUM(m.route_kind <> 'model')           AS avoided_calls,
    SUM(m.cost_usd)                        AS cost_usd,
    SUM(m.cost_usd IS NULL)                AS unknown_cost_calls,
    SUM(m.total_ms)                        AS latency_ms,
    SUM(m.input_tokens)                    AS input_tokens,
    SUM(m.output_tokens)                   AS output_tokens,
    SUM(m.cache_read_tokens)               AS cache_read_tokens,
    SUM(m.cache_write_tokens)              AS cache_write_tokens,
    l.outcome                              AS final_outcome
FROM executions r
JOIN members m ON m.root_id = r.id
JOIN last l    ON l.root_id = r.id AND l.rn = 1
WHERE r.parent_id IS NULL
GROUP BY r.id;
