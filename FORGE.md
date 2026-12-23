# Forge

Local agent runtime. Ollama transport, workflow DAG, bounded tool loop,
capability router. Python owns control flow; the model fills leaves.

## Invariants - do not remove these

- `write_file` refuses to overwrite. `edit_file` refuses unread files.
- `write_file` and `edit_file` syntax-check before writing. Keep both.
- `read_file` is token-budgeted and returns a slice plus where to resume.
- `search` exists so a model can locate a line without reading a file.
- Native tool calling is used only when the model advertises `tools` and the
  engine is the plain one, never `moa.chat`. Everything else uses the fenced
  text protocol, because small models emit fences far more reliably than
  JSON. `extract_tool_call` must keep parsing fences.
- `llm.py` sends `truncate: false, shift: false`. Without them Ollama silently
  drops half the prompt.
- A context-wall error widens the window to the model maximum and retries once.
- Continuations stitch by overlap. Never plain-concatenate: qwen echoes prefill.
- `run_command` never uses a shell unless the caller opted in.
- `http_request` denies private and loopback addresses by default.
- Routing never falls back silently. `NoEligibleEngine` names every exclusion.
- `routing_decisions` and `routing_outcomes` are append-only, enforced by triggers.
- Engine removal is `status = 'disabled'` or `'deprecated'`. Never DELETE.
- Secrets are `{{secret:NAME}}`, resolved at call time, never at config time.
- A background process is killed as a tree: `taskkill /T` on Windows, its
  process group on POSIX. Commands run under a shell, so killing the handle
  kills only the shell; the child keeps running, and `proc.wait()` never
  returns because the child still holds the output pipe.
- A run's background processes and browser pages are closed at run end,
  including those its delegated children opened under `<run>/child/<id>`.
  The browser itself stays up for other runs.

## Rules for changes

- `python -m pytest -q` must pass before you claim a change is done.
- Read a file before editing it. Copy `old_text` exactly.
- One concern per edit. Do not reformat code you did not need to touch.
- Schema changes are additive only - `~/.forge/routing.db` migrates in place.
- A new transport is one adapter module plus one `ADAPTER_SEEDS` entry.
- Update the README when behaviour changes; it is the only map.
- A command or route the README names must exist: `tests/check_readme.py`
  reads the names from the README and fails on any the parser or app lacks.
  Removing one means removing it from the README in the same change.
- Never remove a guard to make a test pass. Explain it or fix the cause.

## Layout

`forge/llm.py` transport · `forge/harness/` graph, agent loop, runner ·
`forge/tools/` files, search, shell, web, memory, browser, procs · `forge/mcp.py` MCP client ·
`forge/routing/` store, router, discovery, benchmarks ·
`forge/server/` FastAPI and the UI · `tests/`

## Known gaps, in priority order

1. No secrets UI. Keys go through `forge mcp` or the keychain by hand.
2. No triggers (cron, webhook, file-watch).
3. Web UI chat cannot choose a folder; runs can. The server takes one
   (`PATCH /api/chats/{id}` with `workspace`), but the UI has no control.

## Built since the gaps above were listed

- Native tool calling, behind the capability gate described in the invariants.
- A headless browser tool (Playwright), one page per run.
- A background process manager (`process_start`, `process_output`,
  `process_stop`).
- MCP servers, registered with `forge mcp`, usable from workflows and chat.

## Sharp edges

- Processes a chat starts live across turns by design: a chat asked to start
  a dev server must leave it up for the user and for later turns. They end at
  `process_stop`, when the chat is deleted (which also closes its browser
  page), or when the Forge server shuts down, which reaps every owner.
- A process tree survives a hard kill of the server. Reaping happens in
  teardown code, which a killed process never runs.
- `_reindent` re-derives indentation for an edit that would not otherwise
  parse. A block written entirely at column 0 gives it no indent hints, so a
  dedent with no closing keyword inside one cannot be seen.
- Peer delivery is at most once. Messages are marked delivered when a node
  for the handle starts, before its model runs, so a node that fails on a
  model error has consumed them unseen. The rows survive in the thread.
  Marking at node completion would make it at least once.
- A job whose workflow will not load is recorded as a failed run when the
  scheduler ticks, but `forge jobs run` and `POST /api/jobs/{job_id}/run`
  raise without writing a run record.
- Job run ids are second-resolution timestamps, made unique only by checking
  the run folder. Inside one server process a job run can share its id with
  a web run, and that id is what owns processes and browser pages.
- The rewrite that dropped the jobs, peers, approvals and moa entry points
  also took MoA out of `GET /api/status` and out of web chat's model check.
  Mixtures still run from workflows; the web UI does not offer them.
