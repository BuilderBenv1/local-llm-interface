# Porting six Hermes Agent v0.21.0 features

Ideas from Hermes Agent's changelog, implemented the Forge way. Branch:
`feature/hermes-port`, off `claude/model-aware-agent-routing-0f0ngm` (the
features build on the routing/discovery work that lives there).

## The map — what exists today

- **Store**: SQLite through the stdlib at `~/.forge/routing.db`
  (`RoutingStore`). There is no Postgres and no pgvector in this repo;
  `schema.sql` documents that and is written as portable SQL. "Migrations" are
  idempotent `CREATE TABLE IF NOT EXISTS` DDL executed on every open.
- **Model metadata pipeline**: `routing/seed.py` (Ollama `/api/show` plus the
  Claude and Kimi catalogues) and discovery promotion both land in the
  `engines` table. Every reader gets engine rows through
  `RoutingStore.engines()`.
- **Tool results enter model context in two loops**: `harness/agent.py`
  `run_agent` (workflow agent nodes) and `chat.py` `send` (ask mode). Both call
  `ToolResult.for_model()`, which today head/tail-truncates at 6k chars.
- **Standing orders**: built-in agents in `forge/agents.py`, overridable by
  `./agents/*.yaml`; workflows in `./workflows/*.yaml`; templates; presets in
  `~/.forge/presets.json`. No memory stores exist yet.
- **Scheduler**: none. Workflow YAML already parses a `triggers:` field that
  nothing executes (README lists triggers as not built yet). The server runs a
  background sweeper task — the pattern a scheduler loop can reuse.
- **Delegation**: none. The `subflow` node kind raises "not available yet".
  `run_agent` is the bounded loop a child would run.
- **Surfaces**: FastAPI JSON endpoints + vanilla JS frontend; argparse
  subcommands in `forge/cli.py`.
- **Tests**: plain scripts with a `check(label, ok)` helper, temp SQLite paths,
  hand-rolled fakes. No pytest, no external test deps.

## Decisions — where the spec and the codebase disagree

1. **"Persist to Postgres" → persist to SQLite**, the way everything else
   does. New shared state DB at `~/.forge/state.db` (`forge/state.py` +
   `forge/state.sql`, following the `RoutingStore` pattern), keeping
   `routing.db` a pure routing audit domain. Portable SQL, so Postgres stays a
   driver swap, not a redesign.
2. **Feature 4 needs a scheduler that does not exist.** Building a minimal one
   completes the README's own "not built yet: triggers" item rather than
   fighting the architecture: a `scheduled_jobs` table, a due-job loop in the
   server (sweeper pattern), and a `forge jobs` CLI. Schedules are intervals
   (`every: 30m`) or a daily time — no cron-expression dependency.
3. **Feature 5 needs delegation that does not exist.** Added as a `delegate`
   tool plus a child registry over `run_agent`, not as new graph machinery —
   the graph stays deterministic; delegation lives inside the agent's box.
4. **No new dependencies** (ground rule): `output_schema` validation is an
   in-house subset of JSON Schema (`type`, `required`, `properties`, `items`,
   `enum`), not the jsonschema package. Same for schedules (no croniter).
5. **"Single choke point" for spillover**: one shared render function that
   both tool loops call — after the change they are two call sites of one
   implementation.

## The six features

1. **model_overrides** — `model_overrides` table in the routing schema, keyed
   by engine id, no FK (a patch may pre-date the model it patches — that is
   the point). Applied in `RoutingStore.engines()`, the one read path, so it
   wins over seed and discovery by construction. Logged once per store
   instance per engine; visible in `forge routing engines`.
2. **Protected instruction writes** — a protected-path guard (project
   `agents/`, `workflows/`, `templates/`, and everything under `~/.forge/` —
   deny by default) consulted by `write_file`/`edit_file`. An agent write to a
   protected path is recorded as a `pending_writes` row with the proposed
   diff, never applied. Approve/reject via `forge approvals` and
   `/api/approvals`. Direct human edits (editor, UI PUT) never pass through
   the tool layer, so they bypass naturally.
3. **Tool-result spillover** — results over a configured threshold (default
   20k chars) are stored whole in `stored_results`; context gets a stub with
   the id, size, and head/tail excerpts. New `fetch_stored_result(id, offset,
   limit)` tool pages through the stored text.
4. **Scheduled jobs with memory, continuity, monitor mode** —
   `scheduled_jobs` + `job_runs` tables; a due-job loop in the server; CLI to
   add/list/run. Per-job `memory` (JSON) injected as `{{memory}}`, updated via
   a job-scoped tool; `continuity: true` injects `{{previous_output}}`; a
   durable notepad tool appends freeform text. Monitor mode hashes the
   channels published by tool nodes at the moment the first agent node would
   run; unchanged hash ⇒ agent nodes skipped, a no-change run logged, no LLM
   call. The hash persists on the job row, updated only when a run reports.
5. **Live subagent orchestration** — `children` table + in-process registry;
   `delegate(agent, task, output_schema?)` returns a child id immediately;
   `list_children()`, `steer(child_id, message)` (injected at the child's next
   loop turn), `stop(child_id, keep_partial)`, `collect(child_id)` (waits,
   returns output + token cost). Schema-validated output gets one retry with
   the validation errors fed back, then the error surfaces in the result.
6. **Peer messaging** — `peer_messages` table; every agent handle has a
   canonical thread (its inbound messages and its replies). `peer_send`
   persists first, then delivery: undelivered messages are injected when a
   run next starts an agent node for that handle; replies via the same tool
   route back and land in both threads. Read-only `/api/peers` + `forge peers`.

One feature at a time, in this order; each lands as its own commit with schema
additions and a script-style test (happy path + one failure).
