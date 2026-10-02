# The execution ledger

Every model call Forge makes is a row in `executions`, in the same SQLite
file as the routing store (`~/.forge/routing.db`). Calls that were avoided
(answered from cache, by code or by a classifier) get rows too, with a cost of
zero. Cost, savings and routing reports all read from this table.

## What a row records

| column | meaning |
|---|---|
| `session_id` | chat id, workflow run id, or `discover` |
| `parent_id` | the root call of the task this call belongs to (see below) |
| `task_type` | from the agent definition in workflows; `unknown` in chat, which classifies nothing |
| `route_kind` | `model`, `cache`, `code` or `classifier` |
| `engine`, `model`, `tier` | `ollama` / `claude` / `kimi`; tier is the node's effort or complexity |
| `prompt_version` | 12-hex hash of the system prompt plus template Forge sent. NULL for Claude and Kimi turns, where Forge sends no system prompt |
| `context_strategy` | `full` for local turns; `engine_session` for Claude/Kimi, which keep their own transcripts |
| `input_tokens`, `output_tokens` | as the engine reported them. NULL means the engine did not say (Kimi) |
| `cost_usd` | Ollama: `0`. Claude: the CLI's `total_cost_usd`, which is the **API-equivalent** figure, not subscription spend. Kimi: NULL (unknown, never guessed) |
| `ttft_ms`, `total_ms` | time to first token (thinking or text) and total. Kimi does not stream, so its first token arrives with its last |
| `outcome` | `accepted` / `retried` / `escalated` / `failed` / `unknown` |
| `done_reason`, `error` | |

Each Ollama HTTP request is its own row, continuation rounds included,
because each is a real call and `Engine.chat` only hands back the last
round's token counts.

## Tasks

A task is one unit of work worth costing as a whole: a chat turn, a workflow
step, a discovery judgement. The first call inside it is the root and every
later call (tool turns, continuations, compaction) has `parent_id` = root. A
task nested in another hangs its root off the outer root.

## Outcomes, and where they come from

| outcome | signal |
|---|---|
| `failed` | the call errored, timed out or was cancelled; set when the row is written |
| `accepted` | chat: the user sent another message without regenerating. Workflow: the step finished |
| `retried` | chat: the user pressed **Regenerate** |
| `escalated` | `ledger.mark(ids, "escalated")` is ready, but nothing escalates yet, so nothing sets it |
| `unknown` | the default, and what the latest turn of every chat stays at |

Outcomes only ever move from `unknown`: a failure is never overwritten, and
the first verdict on a turn is the one that counts. There are no quality
scores.

Regenerating a Claude or Kimi turn re-asks within the engine's own session,
so the model can see it was asked twice. Their CLIs give no way to fork a
session.

## Keeping it off the hot path

Closing a call builds a dict and puts it on an in-memory queue (~30µs,
measured in `tests/test_ledger.py`). One daemon thread owns the connection,
drains the queue every 250ms or 200 items, and writes in one transaction. A
write error is counted (`/api/ledger/health`) and never reaches the model
call. Pending rows are flushed at shutdown.

## Switching it off

```json
// ~/.forge/config.json
{ "ledger": { "enabled": false } }
```

or `FORGE_LEDGER=0` in the environment for one process.

## Looking at it

- `GET /api/ledger/executions?session=<chat id>`: raw rows, newest first
- `GET /api/ledger/health`: writer status and error count
- `sqlite3 ~/.forge/routing.db "select * from executions order by created_at desc limit 20"`

## Migrations

`forge/ledger/migrations/NNN_name.sql`, applied in order by the writer at
start, each recorded in `schema_migrations`. Change the schema with a new
file; never edit one that has already run.

## Cost per task

Migration 004 adds two views:

- `task_members(root_id, id)`: every execution with the root of its task,
  following `parent_id` to any depth.
- `task_costs`: one row per task. It includes total `cost_usd`, `latency_ms`
  (the sum of the calls' own durations, so model time rather than wall
  clock), `model_calls`, `avoided_calls`, token totals including cache
  tokens, `unknown_cost_calls`, `final_outcome` (the outcome of the last
  execution, which is the answer the user saw), and `route` (`engine:model`
  of the root, or `cache` / `code` / `classifier`).

`forge/ledger/reports.py` aggregates over a date range, grouped by task type
or by route. It gives median and p90 cost per task, median and p90 latency,
and acceptance, escalation, retry and failure rates. Two rules keep the
figures honest:

- Cost medians use only tasks whose every call has a known cost. Tasks with
  an unknown cost are counted in `unknown_cost_tasks` and never summed as
  zero.
- Rates use only judged tasks. A final outcome of `unknown`, such as the
  still-open last turn of a chat, is counted in `unjudged`.

The views scan the whole ledger on each query: about 1s for 40k rows, which
is roughly a busy month. That's fine for a single machine, and an index
won't help a recursive view. If it ever gets slow, the fix is a
materialised `task_id` column filled in by the writer.

Endpoints:

- `GET /api/ledger/summary?start=YYYY-MM-DD&end=YYYY-MM-DD&by=task_type|route`
  (defaults to the last 30 days)
- `GET /api/ledger/tasks?start=&end=&task_type=&route=&session=&limit=`

In the UI, the **Costs** tab leads with median cost per task, followed by
tables by task type or route and the most recent tasks.
