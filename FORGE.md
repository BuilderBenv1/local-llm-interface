# Forge

Local agent runtime. Ollama transport, workflow DAG, bounded tool loop,
capability router. Python owns control flow; the model fills leaves.

## Invariants - do not remove these

- `write_file` refuses to overwrite. `edit_file` refuses unread files.
- `write_file` and `edit_file` syntax-check before writing. Keep both.
- `read_file` is token-budgeted and returns a slice plus where to resume.
- `search` exists so a model can locate a line without reading a file.
- The tool protocol is fenced text, not JSON schemas. Small models emit fences.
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

## Rules for changes

- `python -m pytest -q` must pass before you claim a change is done.
- Read a file before editing it. Copy `old_text` exactly.
- One concern per edit. Do not reformat code you did not need to touch.
- Schema changes are additive only - `~/.forge/routing.db` migrates in place.
- A new transport is one adapter module plus one `ADAPTER_SEEDS` entry.
- Update the README when behaviour changes; it is the only map.
- Never remove a guard to make a test pass. Explain it or fix the cause.

## Layout

`forge/llm.py` transport · `forge/harness/` graph, agent loop, runner ·
`forge/tools/` files, search, shell, web, memory · `forge/mcp.py` MCP client ·
`forge/routing/` store, router, discovery, benchmarks ·
`forge/server/` FastAPI and the UI · `tests/`

## Known gaps, in priority order

1. No secrets UI. Keys go through `forge mcp` or the keychain by hand.
2. No native tool calling; the protocol is fences even when the model
   advertises the `tools` capability.
3. No browser tool. No background process manager.
4. No triggers (cron, webhook, file-watch).
5. Web UI chat cannot choose a folder; runs can.