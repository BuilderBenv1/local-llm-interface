# Model-aware routing

Which engine runs a task is a query against a capability store, not a name in
code. The store is SQL (`forge/routing/schema.sql`), the router
(`forge/routing/router.py`) reads it, and every decision and outcome is logged
back into it, so routing gets better as the log grows.

```
task (type, complexity, context needed)
        |
        v
  eligibility filter          <- engines table: status, context window,
        |                        adapter, tool support
        v
  weighted scoring            <- routing_weights x (priors + observed outcomes
        |                        + cost + latency + headroom)
        v
  decision, logged            -> routing_decisions (append-only)
        |
        v
  the task runs
        |
        v
  outcome, logged             -> routing_outcomes (append-only) - feeds the
                                 next decision's reliability score
```

## Using it

```
forge routing seed        # register everything this machine can reach
forge routing engines     # what is registered, and its status
forge routing explain --task-type coding --complexity high --context 8000
forge routing failures    # observed failure modes, worst first
forge run build-tool -m auto -i "goal=..."     # route each step
```

In the web UI, starting a run with `model: "auto"` does the same. The store
lives at `~/.forge/routing.db` (SQLite via the standard library - see
*Why SQLite* below).

A workflow node can declare its shape; an agent definition can declare its
defaults:

```yaml
# agents/myagent.yaml
task_type: coding          # must exist in the task_types table
effort: high               # low | medium | high

# workflow node
- id: build
  kind: agent
  agent: myagent
  complexity: 0.9          # overrides the agent's effort for this node
```

Precedence is unchanged from before routing existed: an explicit `model:` on
the node wins, then the agent's `model:`, then the run's chosen model. The
router engages only when none of those pinned anything (the run's model is
`auto`), so complexity-tier routing composes with explicit choices instead of
fighting them.

## Adding an engine

Insert a row. Nothing else.

- **A model on an existing transport** (a new Ollama pull, a new alias in the
  Claude or Kimi catalogue): `forge routing seed` finds it and inserts the
  row for you, with per-adapter starting values. Or insert by hand:

  ```sql
  INSERT INTO engines (engine_id, adapter, context_window, cost_per_call)
  VALUES ('somename:13b', 'ollama', 32768, 0.0);
  INSERT INTO engine_capabilities (engine_id, task_type, prior, note)
  VALUES ('somename:13b', 'coding', 0.6, 'strong on the internal eval');
  ```

  `engine_id` follows the runtime convention from `forge/chat.py`: a bare
  name is a local Ollama model, `claude:<alias>` and `kimi:<alias>` are the
  hosted CLIs.

- **A genuinely new transport** needs one adapter module (like
  `forge/claude_code.py`) plus a seed profile in
  `forge/routing/seed.py:ADAPTER_SEEDS`. That is the only code a new engine
  can ever require, and it is per-transport, never per-model. Routing logic
  itself does not change.

Priors are starting opinions, not verdicts: with the default
`smoothing_k = 6`, six real outcomes weigh as much as the prior, and the log
takes over from there.

## Removing an engine

Set status. Never `DELETE` - a trigger blocks it, because
`routing_decisions` and `routing_outcomes` reference engines and an audit
trail must keep its subjects.

- **Temporarily out** (uninstalled, CLI signed out):

  ```sql
  UPDATE engines SET status = 'disabled' WHERE engine_id = '...';
  ```

  `forge routing seed` does this automatically for local models that are no
  longer installed, and flips them back when they return.

## Deprecating an engine

Permanent retirement, without breaking history:

```sql
UPDATE engines
SET status = 'deprecated', deprecated_at = CURRENT_TIMESTAMP,
    replaced_by = 'its-successor'          -- optional, but say so if known
WHERE engine_id = 'old-engine';
```

What this guarantees:

- The engine is never routed to again (eligibility requires `enabled`).
- Every historical decision and outcome still joins to its row - reports over
  old runs keep working forever.
- A re-seed **cannot resurrect it**: `upsert_engine` refuses to change the
  status of a deprecated row, so rediscovery on the next sweep does not undo
  the decision.
- `replaced_by` gives audit queries a forwarding address.

## Tuning the scoring - data, not code

For each eligible engine the router computes four signals in [0, 1]:

| signal        | source |
|---------------|--------|
| `reliability` | `(prior * k + observed * n) / (k + n)` - the seeded prior in `engine_capabilities` blended with mean outcome quality for this (engine, task type) over the recent window |
| `cost`        | `1 / (1 + est_usd / cost_scale)` from the engine's cost columns; unknown scores neutral (0.5). Hosted subscription engines are seeded NULL, not 0, so they never look cheaper than local |
| `latency`     | same shape, preferring observed mean latency from the outcome log over the seeded estimate |
| `headroom`    | context window against 2x the declared need - a comfortable fit beats a squeeze |

Each weight is scaled by task complexity `c`:

```
effective_weight = weight * max(0, 1 + complexity_bias * (2c - 1))
score            = sum(effective_weight_i * signal_i) / sum(effective_weight_i)
```

A positive bias makes a signal matter more as tasks get harder. With the
shipped defaults, reliability dominates hard tasks and cost/latency dominate
easy ones - which is what makes effort tiers and capability routing compose:
easy work flows to whatever is cheap and quick, hard work to whatever the log
says actually delivers, and no tier is ever spelled as a model name.

All of it is adjustable live:

```sql
UPDATE routing_weights SET weight = 0.8 WHERE name = 'cost';
UPDATE routing_config  SET value  = 12  WHERE name = 'smoothing_k';
```

Ties break deterministically: score, then estimated cost, then engine id.

## Failing loudly

If nothing is eligible the router raises `NoEligibleEngine` naming every
registered engine and the exact reason each was excluded (disabled, context
too small, wrong adapter for the call site, no native tools). The runner
fails that node with the full message. There is no fallback default - a
router that quietly falls back to a favourite is hardcoding with extra steps.
(The pre-existing "any installed qwen3" fallbacks in the server and CLI still
cover the *non*-routed paths, where the user picked a concrete model; they
are unchanged.)

## Why SQLite, and the Postgres path

The Phase-1 survey (below) found **no Postgres, pgvector, or SQL anywhere in
this repo** - persistence is JSON/JSONL under `~/.forge/`, and the project
deliberately carries near-zero dependencies (it wrote its own mini-YAML
reader to avoid one). So the store runs on the standard library's `sqlite3`,
and the DDL is written as portable SQL: TEXT ids generated in the
application, 0/1 integer booleans, `CURRENT_TIMESTAMP` defaults, standard
`CHECK`/`REFERENCES`/views. Moving to Postgres means running `schema.sql`
with three mechanical substitutions:

1. `INSERT OR IGNORE` -> `INSERT ... ON CONFLICT DO NOTHING`.
2. `CREATE VIEW IF NOT EXISTS` -> `CREATE OR REPLACE VIEW`.
3. The append-only triggers become a trigger function:

   ```sql
   CREATE FUNCTION forbid() RETURNS trigger AS $$
   BEGIN RAISE EXCEPTION 'this table is append-only'; END;
   $$ LANGUAGE plpgsql;
   CREATE TRIGGER outcomes_append_only
   BEFORE UPDATE OR DELETE ON routing_outcomes
   FOR EACH ROW EXECUTE FUNCTION forbid();
   -- likewise routing_decisions, and DELETE on engines
   ```

`RoutingStore` is the only file that speaks to the driver.

## What Phase 1 found, and how it shaped this design

1. **Engine selection was scattered across nine places** - prefix dispatch in
   `chat.py`, a hardcoded tier list in `claude_code.py`, preference lists in
   `cli.py`, three silent `qwen3` fallbacks in `server/app.py`, a regex in
   the UI, per-agent overrides. The store is now the one place that knows
   who exists; the `node -> agent -> run` precedence chain was kept because
   it is a good convention, with routing slotted in as the final resolver
   instead of a hardcoded default.
2. **Engine identity already had a convention** - the prefixed model string
   (`claude:sonnet`, bare name = local). Reused as `engine_id` so every
   historical record matches the identifier the runtime actually dispatches
   on.
3. **Kimi's catalogue was already data-driven** (read from its config, "so
   adding a provider... without a change to this file") while Claude's was a
   hardcoded list. The seed module generalises the Kimi approach: catalogues
   and the Ollama tag list are read live and become rows.
4. **Capability metadata existed informally**: `ModelInfo.capabilities` from
   `/api/show` (with a documented rule to trust only that endpoint), VRAM-fit
   verdicts in `hub.py`, judged fit verdicts in `discover.py`, cost captured
   per Claude turn, and folk knowledge in comments ("mid-size instruct beats
   the biggest model for agent work"). The schema gives all of that a home:
   columns for the hard facts, priors for the opinions, the outcome log for
   the evidence.
5. **Tasks had no declared shape** - a `Node` said *how* to run (tool caps,
   token budgets) but not what kind of work or how hard. `task_type`/`effort`
   on agents and `complexity` on nodes add the declaration; `TaskSpec` is
   the contract at the routing boundary.
6. **There was no effort-based subagent matching in code** (the Claude tier
   list was only a UI catalogue), so "compose with it" meant composing with
   the real mechanisms: the model-precedence chain, and the harness's
   constraint that workflow agent nodes execute through Ollama only. That
   constraint became the `adapters` filter on `TaskSpec` - eligibility
   depends on what the call site can execute, declared honestly, rather than
   pretending every engine is runnable everywhere.
7. **The repo already had an append-only habit** (`EventLog`, "a run held
   only in memory is a run you lose") and an atomic-write habit. The
   decision/outcome tables follow it, enforced by triggers rather than
   discipline.

---

# Capability-gap discovery

When routing notices work nothing can do - or nothing can do well - that is
recorded and acted on, but adoption of anything new stays a human decision.

```
router: no eligible engine, or best score < gap_quality_threshold
   |
   v
capability_gaps (append-only; deduplicated per task type + reason per hour)
   |
   v  forge routing discover --task-type <t>     (or the background sweep)
Hugging Face scan  ->  HARD FILTERS  ->  ranked shortlist
   |                    format / license / size    (discovery_candidates,
   v                                                rejections recorded too)
forge routing stage --candidate <id>
   |   downloads into ~/.forge/staging/, imports as forge-staged/<slug> -
   v   NEVER an engine row
forge routing bench --staged <id>
   |   same suite, same box, staged AND active baseline -> evaluation_log
   v   (staged rows tagged 'staged', never 'active')
promotion_proposals (only if the margin is beaten)
   |
   v  forge routing proposals / approve / decline
approved -> tag renamed, engine row inserted, prior seeded from the benchmark
```

## The hard filters

- **Format - pickle is rejected outright.** Loading a pickle is arbitrary
  code execution, so any `.bin`/`.pt`/`.pth`/`.ckpt`/`.pkl` weight file
  anywhere in a repo disqualifies the whole repo, even if safetensors sit
  beside it. Allowed weight containers are **safetensors and GGUF** - the
  brief said safetensors-only, but GGUF is the one format the Ollama runtime
  here can execute, and it shares the no-code-on-load property; excluding it
  would leave the pipeline unable to adopt anything runnable. This is a
  security policy, so it lives as constants in `forge/routing/discovery.py`,
  not in a table.
- **License - allow-list, default deny.** The `allowed_licenses` table ships
  with the plainly permissive set (apache-2.0, mit, bsd, cc0, cc-by). No
  license tag means rejected. Widening it is a deliberate INSERT:
  `INSERT INTO allowed_licenses (license, note) VALUES ('...', 'why');`
- **Size - checked before download.** Reported file sizes are measured
  against `staging_disk_budget_gb` minus what staging already holds, and
  against the VRAM budget when the hardware is readable. Downloads also
  refuse to stream past a file's declared size.

Ranking (downloads, likes, recency, a bump for repos publishing benchmark
metadata via `model-index`) orders the shortlist and does nothing else -
those are candidate filters, not trust signals. Trust is only ever the local
benchmark, which is why the rank weights are module constants rather than
`routing_weights` rows: they can never influence a routing or promotion
decision.

## Benchmarks

One small fixed suite per task type in `forge/routing/benchmarks.py`, scored
mechanically (contains/regex/number/word-count, partial credit) at
temperature 0. A task type without a registered suite cannot be scanned for
- `scan` refuses loudly - because a candidate that cannot be evaluated could
only ever be adopted on popularity, which is the thing this pipeline exists
to prevent. Register a suite for a new task type with
`benchmarks.register(Suite(task_type=..., search=[...], cases=[...]))`; a
`Case` takes a custom `score` callable when the built-in scorers are not
enough (executing generated code, a model judge, image metrics).

Baselines run the same suite on the same box and land in the same
`evaluation_log`, tagged `active`; staged rows are tagged `staged`.

## Proposal, never auto-adoption

A staged model earns a `promotion_proposals` row only by beating the active
baseline's mean by `promotion_margin` (default 0.08) - or, when the gap had
no engine at all, by clearing `gap_quality_threshold`. Review and decide:

```
forge routing proposals            # deltas, license, size, ids
forge routing approve --proposal <id>
forge routing decline --proposal <id> --note "why"
forge routing discard --staged <id>     # free the tag and the disk
```

Approval is the single door from staged to active: the staged tag is renamed
to its final name, an `engines` row is inserted (adapter `ollama`, enabled),
and the benchmark score seeds its capability prior (capped at 0.9 - the log
still gets the last word). From there the ordinary routing loop governs it.

**The exception:** `autonomous_promotion` in `routing_config` lets the
background sweep run the whole pipeline - stage, benchmark, promote - with
no human in the loop, recording `decided_by = 'auto'` on the proposal it
approves. It ships `0` and is meant only for sandboxed, non-client-facing
setups:

```sql
UPDATE routing_config SET value = 1 WHERE name = 'autonomous_promotion';
```

With it off (the default, and the right setting anywhere real work runs),
the unattended sweep only ever *scans* unanswered gaps - metadata queries,
candidates recorded, nothing downloaded, nothing executed.

## Knobs

All in `routing_config`: `gap_quality_threshold`, `gap_dedup_minutes`,
`staging_disk_budget_gb`, `discovery_shortlist`, `promotion_margin`,
`autonomous_promotion`. The schema additions are new tables only, so the
existing `~/.forge/routing.db` migrates in place the first time the store
opens it.
