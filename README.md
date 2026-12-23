# Forge

A local agent runtime. You define workflows, it runs them against your own
Ollama models, and you watch it happen.

Everything runs on your machine. No API keys, no cloud, no per-token cost.

```
python -m forge          # opens the UI at http://127.0.0.1:8757
```

---

## Why this exists

Pointing a local model at a big task the way you'd point a cloud chat model at
one produces this:

```
you -> one huge prompt -> model -> 50k tokens of reasoning -> CUT OFF
```

Forge replaces that with many small, individually bounded steps. Python owns the
control flow; the model fills in the leaves. The result is that step 12's prompt
is the same size as step 2's.

## How a workflow works

A workflow is a graph of typed nodes in a YAML file:

| node | what it does |
|---|---|
| `agent` | An LLM step with tools, run in a bounded loop with isolated context |
| `tool` | A tool called directly, no model involved. Its exit code decides pass/fail |
| `branch` | Picks a path from a fixed set of named cases |
| `map` | Runs a set of nodes once per item in a list |
| `human` | Pauses for input |

Nodes pass data through **named channels**, never a shared transcript. That is
the whole reason it stays flat as a run gets long — a node sees only what it
declared it needs.

```yaml
name: Build a small tool
inputs:
  goal: what the tool should do

nodes:
  - id: plan
    kind: agent
    agent: planner
    prompt: |
      Goal: {{goal}}
      List the files needed. Do not write any code.

  - id: build
    kind: agent
    agent: builder
    needs: [plan]
    inputs: { plan: plan.text }
    tools: [read_file, write_file, edit_file, list_files, run_command]
    max_tool_calls: 12
    prompt: |
      Goal: {{goal}}
      The plan: {{plan}}
      Create each file, then run the tests and fix what fails.

  - id: test                    # deterministic: no model, exit code decides
    kind: tool
    tool: run_command
    needs: [build]
    args: { command: python -m pytest -q }
```

## What it does today

Verified end to end against a local 9B model: this workflow planned, wrote four
files, ran the tests, and the three generated tests pass under an independent
`pytest` run.

- **Web UI** — live node timeline, streaming output, tool calls as they happen,
  workspace file browser, workflow editor, model switcher
- **CLI** — `forge run`, `check`, `list`, `validate`
- **Tools** — files (read/write/edit/list), allowlisted shell, HTTP,
  headless browser (Playwright), background processes
- **Native tool calling** — models that advertise the `tools` capability get
  JSON tool schemas; every other model keeps the fenced text protocol
- **MCP servers** — `forge mcp` registers a server; its tools are offered to
  chat and can be named in a workflow node as `server.tool`
- **Agents** — builder, researcher, planner, reviewer, writer, summariser
- **Capability routing** — run with `-m auto` and each step picks its engine
  from a SQL capability store that learns from recorded outcomes
  (see `docs/routing.md`)
- **Gap discovery** — routing shortfalls are logged as capability gaps;
  `forge routing discover` finds candidates (safetensors/GGUF only, licence
  allow-list, sized before download), benchmarks them in staging, and opens
  a proposal you approve — never auto-adopts
- **Model overrides** — `forge routing override` patches discovered metadata
  (context window, pricing, capability flags) and wins over every re-seed
- **Protected writes** — an agent that tries to rewrite its own standing
  orders (agents/, workflows/, templates/, ~/.forge) is queued for your
  approval (`forge approvals`), never applied silently
- **Result spillover** — oversized tool results are stored whole and stubbed
  in context; agents page through them with `fetch_stored_result`
- **Scheduled jobs** — `forge jobs add --every 30m` runs a workflow on a
  clock, with per-job memory, continuity, a notepad, and a monitor mode
  that skips the LLM entirely when the observed input has not changed
- **Delegation** — an agent can `delegate` to another, then `steer`, `stop`
  or `collect` it, with token cost in every result and optional
  output-schema validation
- **Peer messaging** — agents message each other by handle (`peer_send`);
  every thread is durable and inspectable (`forge peers`)
- **MoA virtual engines** — `moa:<name>` fans a prompt to several reference
  models in parallel and one aggregator synthesises the answer; tool turns
  bypass to the aggregator, and `forge moa calls` shows the true per-call
  cost against a single-model run
- **Runs persisted** to `~/.forge/runs/<id>/` with a full event log, replayable

```
python -m forge.cli check                 # what's installed and working
python -m forge.cli run build-tool -i "goal=a CSV to JSON converter"
```

## HTTP API

The web UI talks to the server over these routes, all on 127.0.0.1.
`tests/check_readme.py` fails if one listed here is missing from the app, so
this list is also the contract.

- **Runs** — `GET /api/runs`, `POST /api/runs`, `GET /api/runs/{run_id}`,
  `POST /api/runs/{run_id}/resume`, `POST /api/runs/{run_id}/stop`,
  `GET /api/runs/{run_id}/events`, `GET /api/runs/{run_id}/files`,
  `GET /api/runs/{run_id}/file`, and `GET /api/runs/{run_id}/children` for
  the delegation registry
- **Chats** — `GET /api/chats`, `POST /api/chats`, `GET /api/chats/{cid}`,
  `PATCH /api/chats/{cid}`, `DELETE /api/chats/{cid}`,
  `POST /api/chats/{cid}/send`
- **Workflows and library** — `GET /api/workflows`,
  `GET /api/workflows/{wid}`, `PUT /api/workflows/{wid}`,
  `POST /api/workflows/from-template`, `GET /api/templates`,
  `GET /api/agents`, `POST /api/agents`, `GET /api/presets`,
  `POST /api/presets`, `DELETE /api/presets/{pid}`, `GET /api/usage`,
  `GET /api/suggestion/{wid}`
- **Approvals** — `GET /api/approvals` lists queued writes;
  `POST /api/approvals/{write_id}` with `{"decision": "approve"}` or
  `"reject"` decides one
- **Jobs** — `GET /api/jobs`, `POST /api/jobs`, `GET /api/jobs/{job_id}`,
  `POST /api/jobs/{job_id}/run`, `PATCH /api/jobs/{job_id}`,
  `DELETE /api/jobs/{job_id}`
- **Peers** — `GET /api/peers`, `GET /api/peers/{agent}`
- **Models and machine** — `GET /api/status`, `GET /api/hardware`,
  `GET /api/discover`, `POST /api/discover`, `GET /api/profile`,
  `POST /api/profile/purpose`, `POST /api/models/pull`,
  `POST /api/models/remove`

## The guards, and why each one exists

Every one of these was added because a real run failed without it — not from
first principles.

- **Never blindly concatenate a continuation.** Whether Ollama echoes an
  assistant prefill back is template-dependent: llama3 returns only the new
  text, qwen3 repeats everything first. Concatenating duplicates the whole file
  every round, and the result still parses, so nothing errors.
- **Failures carry their output, not just an error line.** An early version
  returned `exit code 4` without pytest's message underneath. The model spent
  eleven tool calls re-running the same command blind.
- **`write_file` syntax-checks before writing.** The model carried JSON quote
  escaping into a non-JSON block and wrote unparseable Python — then reported
  success. Broken files are now refused with a precise error.
- **`write_file` refuses to overwrite.** Small models clobber working code
  constantly. `edit_file` refuses to touch a file this node hasn't read.
- **Protocol examples use real names.** With placeholders like `argument_one`,
  the model copied them verbatim as argument names.
- **Thinking markup is stripped.** `think:false` on qwen3 injects a pre-closed
  `<think></think>`, which small models mirror back and loop on.
- **A stuck detector** watches for the same tool failing repeatedly and tells
  the model to stop retrying and read the error.
- **Shell has no shell.** Commands are argument lists against an allowlist,
  jailed to the workspace, timed out, output capped. A pipe or redirect needs
  an explicit `shell: true` and is otherwise refused, because in shell mode
  only the first word is checked. `run_command` and `process_start` share
  these rules and the same allowlist.
- **HTTP blocks private and loopback addresses** unless a workflow opts in.
- **A stopped process takes its children with it.** Commands run under a
  shell, and killing only the shell left `python -m http.server` serving
  after its run had ended. Processes are killed as a tree, and a run's
  processes and browser pages, its delegated children's included, are
  closed when the run ends.

## Not built yet

File-watch and webhook triggers, sub-workflows.

## Requirements

Python 3.13+, [Ollama](https://ollama.com) running locally, and one model:

```
ollama pull qwen3:8b
pip install -r requirements.txt
```

The browser tools also need Chromium. Everything else runs without it:

```
python -m playwright install chromium
```

## Layout

```
forge/
  llm.py            Ollama engine: the guard, continuation, stitching
  agents.py         role definitions
  state.py          shared state store (~/.forge/state.db) + state.sql
  approvals.py      protected instruction writes
  spill.py          tool-result spillover
  jobs.py           scheduled jobs: memory, continuity, monitor mode
  delegation.py     live subagent orchestration
  peers.py          peer messaging between agent handles
  moa.py            Mixture-of-Agents virtual engines
  routing/          capability store (SQL) + the model-aware router
  harness/
    graph.py        workflow DAG, validation, mini-YAML reader
    agent.py        the bounded tool loop
    runner.py       the executor and event log
  tools/            files, shell, http, browser, processes
  server/           FastAPI + the web UI
workflows/          your workflows
docs/               design spec and implementation plan
```
