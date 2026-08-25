# Forge — Local Agentic Build System for Ollama

**Status:** design approved (Approach A + bounded enum junctions)
**Date:** 2026-08-25
**Host:** Windows 11, Python 3.14, Ollama 0.32.15 at `http://localhost:11434`
**Local models:** `hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M`, `hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`, `llama3.1:8b`

---

## 1. Problem

Driving a local model the way you drive a cloud chat model produces this:

```
User -> one huge prompt -> LLM -> 50k tokens of reasoning + code -> CUT OFF
```

Three independent causes stack:

1. **The context window is smaller than it looks.** Ollama applies a modest default
   `num_ctx` when the caller does not set one. A model advertising a large context
   runs in a small window, and the earliest content silently falls out.
2. **Reasoning-tuned models spend the budget before the deliverable.** Qwen3-family
   models think by default. Given one large task, thinking is unbounded and competes
   with the answer for the same generation budget.
3. **Truncation is invisible.** Ollama reports `done_reason: "length"` in the final
   stream chunk. Naive clients discard it, so a cut-off file is indistinguishable
   from a finished one.

None of these are fixed by better prompting. They are fixed by owning the loop.

## 2. Goals

- Replace one huge generation with many small, individually-bounded generations.
- Guarantee that no artifact is ever silently truncated.
- Keep prompt size approximately constant as a project grows from 3 files to 40.
- Persist every run to disk; make every run resumable after a crash or reboot.
- Provide a local, offline, zero-build web UI with per-role model switching.
- Produce both code projects (with real test execution) and multi-file documents.

## 3. Non-goals

- Multi-user, auth, or remote hosting. Localhost, single user.
- Cloud model support. Ollama only.
- A general-purpose autonomous agent. Control flow is Python's, not the model's.
- Editing large pre-existing repositories. v1 generates into a fresh workspace.

## 4. Why not a ReAct tool-calling agent (Approach B)

B is the standard shape — Cline, OpenHands, aider and Claude Code are all
approximately B. B works there because four things are true simultaneously:

1. A 200k-1M context window absorbs a monotonically growing transcript.
2. Prompt caching makes re-sending that transcript nearly free.
3. Function calling is reliable.
4. The model is trained for agentic restraint — act after a short think.

A local Q4 9B-27B model has none of the four. Under B, transcript growth exhausts
the window around step 10-20, tool-argument correctness degrades first under
quantization, and a reasoning-tuned model re-runs the unbounded-thinking pathology
before every single tool call.

**Approach A is B with context management moved out of the model's head and into
Python**, because the model cannot do that job itself.

Recovery path: a future `freeform` step kind can run a bounded B-style tool loop
*inside a single step*, with its own token budget and throwaway context. B nested
inside A, boxed.

## 5. Architecture

```
                    Orchestrator  (deterministic Python state machine)
                          |
   PLAN ---------------------------------------- structured JSON -> plan.json
     |
     +-- WRITE step 1 ---+
     +-- WRITE step 2 ---+   each step: fresh minimal context
     +-- WRITE step 3 ---+   each step: exactly one artifact
     |                       each step: capped budget + auto-continuation
   VERIFY ------------------ real subprocess (pytest / node --check / tsc)
     |
   REPAIR ------------------ bounded retries, sees only failure + one file
     |
   PACKAGE ----------------- zip
```

### 5.1 Layer map

```
forge/
  llm/
    client.py        async httpx transport over Ollama NDJSON
    registry.py      /api/show cache: real max ctx, capabilities, family detection
    guard.py         *** the anti-overthinking + anti-truncation layer ***
    budget.py        token estimation with per-model self-calibration
    roles.py         role -> (model, preset) resolution
  protocol/
    fences.py        <<<FILE path>>> emit + defensive parse
    schemas.py       JSON Schemas for structured decisions
    extract.py       think-block stripping, preamble/postamble removal
  core/
    session.py       session store: dirs, metadata, event log
    plan.py          Plan / Step dataclasses, DAG, status transitions
    orchestrator.py  the state machine + event bus
    symbols.py       symbol index (python ast; js/ts regex)
    context.py       *** the context assembler ***
    runner.py        allowlisted, jailed, timed subprocess execution
    verify.py        language detection -> check command sets
    steps/           one module per step kind
  server/
    app.py           FastAPI: REST + SSE
    static/          index.html, css/, js/  (no build step, no CDN)
  config.py
  cli.py
  __main__.py
```

## 6. Data model

```python
@dataclass
class Completion:
    text: str
    thinking: str
    done_reason: str            # "stop" | "length" | "load" | ...
    prompt_eval_count: int
    eval_count: int
    total_duration_ms: int
    model: str
    continuations: int = 0      # how many continuation calls were stitched in
    truncated_final: bool = False   # hit MAX_CONTINUATIONS and still not done

@dataclass
class Step:
    id: str
    kind: str                   # plan | write_file | write_section | verify
                                # | repair | package | summarize | freeform
    title: str
    deps: list[str]
    spec: dict                  # kind-specific payload
    status: str                 # pending | blocked | running | done
                                # | failed | skipped
    attempts: int = 0
    artifact: str | None = None # workspace-relative path
    tokens_in: int = 0
    tokens_out: int = 0
    model: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    error: str | None = None

@dataclass
class RolePreset:
    model: str
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    repeat_penalty: float
    num_ctx: int                # a REQUEST; the effective value is resolved
                                # per-model as max() across roles — see guard §7.2
    num_predict: int            # must be > 0; 0 means "unset" to Ollama, not zero
    think: bool | str           # False unless the model has the thinking capability
    stop: list[str]

@dataclass
class ModelInfo:               # cached from /api/show, never /api/tags
    name: str
    family: str                # e.g. "qwen35", "llama"
    max_context: int           # <arch>.context_length
    capabilities: set[str]     # completion|tools|thinking|vision|insert|embedding
    template_engine: str       # "jinja" | "go"
    modelfile_stops: list[str]
    pinned_num_ctx: int | None # resolved once, fixed for the process lifetime
    granted_context: int | None  # observed from /api/ps after first load
```

Roles: `planner`, `coder`, `fixer`, `summarizer`, `writer`.

## 7. The guard — how truncation is made impossible

`llm/guard.py` wraps every model call. Nothing else in the codebase talks to
`llm/client.py` directly.

Responsibilities, in order:

1. **Send `truncate: false` and `shift: false` on every request.** Both default to
   silent data loss (§19.1, §19.2). This is the single most important line of code
   in the project.
2. **Pin `num_ctx` per *model*, not per role.** `num_ctx` is a load-time option;
   varying it reloads the model (~4.7s measured). The effective value for a model is
   `max(num_ctx across all roles using it)`, clamped to the model's real max from
   `/api/show`, and fixed for the process lifetime. Confirm the window actually
   granted by reading `context_length` from `/api/ps` after first load.
3. **Gate `think` on the `thinking` capability.** A truthy `think` against a
   non-thinking model is HTTP 400, not a no-op. `think: false` is safe to send
   unconditionally and is the default for every role except `planner`. Accepted
   values are `true`, `false`, `"low"`, `"medium"`, `"high"`, `"max"`.
   Capabilities come from `/api/show` only — `/api/tags` under-reports them (§19.5).
4. **Budget the prompt before sending.** Estimate prompt tokens; if
   `prompt + num_predict + reserve > num_ctx`, degrade the context in a fixed order
   (drop full file bodies -> drop older symbols -> fall back to the brief alone).
   Emit a `context_degraded` event. With `truncate: false` the server's 400
   `exceed_context_size_error` (carrying `n_prompt_tokens` and `n_ctx`) is the
   backstop if the estimate was wrong — recalibrate the estimator from it.
5. **Stream and accumulate two separate buffers** — `message.thinking` and
   `message.content` — emitting deltas to the event bus. Ollama returns thinking as
   a structured field; never regex for `<think>` on the wire. (The text-level
   stripper in `protocol/extract.py` remains, but only as defence against a model
   leaking tags into `content`.)
6. **Detect truncation and continue.** `done_reason == "length"` is overloaded —
   disambiguate first:
   ```
   if num_predict > 0 and eval_count >= num_predict:  hit OUR token cap  -> continue
   else:                                              hit the CONTEXT wall -> re-plan
   ```
   Only the first case is continuable. The second means the step's context design is
   wrong and continuing would loop. On `done_reason == "length"`:

```
accumulated = resp.text
n = 0
while resp.done_reason == "length" and n < MAX_CONTINUATIONS:
    n += 1
    emit("continuation", step_id, n)
    resp = call(base_messages + [{"role": "assistant", "content": accumulated}],
                continue_hint)          # assistant prefill
    accumulated += resp.text
```

   Continuation is **verified working** via trailing-assistant-message prefill on
   `/api/chat` (§19.8). Three hard requirements:
   - the continuation request must send `think: false` — on the qwen35 template a
     truthy `think` re-opens `<think>` and discards the prefill position
   - the response contains *only* the continuation; the caller concatenates
   - if `prompt_eval_count` approaches `num_ctx`, stop appending and fail the step
     rather than looping into `exceed_context_size_error`

   The continuation hint instructs: resume exactly at the cut point, no preamble,
   no restating, no re-opening the fence. If `MAX_CONTINUATIONS` is exhausted the
   completion is flagged `truncated_final` and the step fails loudly — never silently.
7. **Clean the output.** Strip leaked think tags, leading acknowledgements
   ("Sure! Here's..."), and trailing explanation, before anything downstream sees it.

### 7.1 Pre-emptive splitting

Continuation is a safety net, not the plan. The planner's JSON schema requires an
`est_lines` field per file. Any file estimated over `MAX_FILE_LINES` (default 400)
is split at plan time into multiple files, or into multiple `write_section` steps
against one file. The cheapest way to never be cut off is to never generate
anything long enough to cut off.

## 8. The context assembler

The mechanism that keeps prompts flat. For a `write_file` step, `core/context.py`
builds a prompt from exactly these parts:

| part | source | typical size |
|---|---|---|
| role system prompt | `prompts.py`, terse, output-shape primed | ~120 tok |
| project brief | generated once by the summarizer, cached on the session | ~200 tok |
| file contract | this step's `spec`: path, purpose, required exports | ~150 tok |
| symbol index | `symbols.py` over all files written so far — signatures only | ~30 tok/file |
| full bodies | only files the plan marked `needs_full` for this step, max 2 | ~600 tok |
| output instruction | fence template + hard constraints | ~80 tok |

Result: **roughly 1,200-2,500 tokens per call regardless of project size.** The
conversation transcript is never replayed into a step. Steps do not see each
other's reasoning, only each other's interfaces.

Symbol extraction:
- `.py` -> stdlib `ast`; emit `def name(sig) -> ret`, `class Name: methods`, constants
- `.js` `.mjs` `.ts` `.tsx` -> regex over `export function|const|class|default`,
  plus `interface`/`type` for TS
- other -> first non-blank line + file size only

## 9. Protocol — two channels, deliberately different

**Decisions** travel as JSON via Ollama structured outputs (`format` = JSON Schema).
Small payloads, machine-validated, retried on schema failure.

**Artifacts** travel as delimiter fences, never JSON:

```
<<<FILE src/app.py>>>
from fastapi import FastAPI
...
<<<END FILE>>>
```

Rationale: asking a Q4 9B model to JSON-escape 400 lines of source is a reliable
way to produce unparseable output — every quote, newline and backslash is a chance
to fail, and one failure invalidates the whole payload. Fences degrade gracefully.

`protocol/fences.py` parses defensively and tolerates:
- missing `<<<END FILE>>>` (accept to end of output, flag it)
- the body wrapped in markdown code fences (unwrap)
- nested triple-backticks inside the body (do not terminate on them)
- chatty preamble before the first fence, postamble after the last
- a path disagreeing with the requested path (prefer requested, warn)

## 10. Orchestrator

A plain state machine over the plan DAG. No model call decides what runs next.

```
INIT -> PLAN -> [ready steps in dependency order] -> VERIFY -> REPAIR? -> PACKAGE -> DONE
                          ^                                        |
                          +----------------------------------------+  (bounded)
```

Steps execute sequentially in v1 — the local GPU is the bottleneck and parallelism
would only cause model reload thrash. Each transition appends to `events.jsonl` and
pushes to the SSE bus.

### 10.1 Model batching — a scheduling requirement, not an optimisation

Measured on this box: only one model stays resident, and every swap costs **3–6s**
of pure load time. Naive plan-order execution that alternates planner/coder/fixer
would spend most of its wall-clock reloading.

The scheduler therefore picks the next step as: *among all steps whose dependencies
are satisfied, prefer one whose model is already resident.* Ties break on plan order.
This converts N reloads into one per model, is invisible to the user (the DAG is
still honoured), and requires no plan changes.

Supporting rules:
- `keep_alive: -1` for the model with the most remaining steps; `"30s"` for the rest,
  so the hot model is never the eviction victim.
- Pre-warm the next model with a bare load (`prompt: ""`) during a long verify step.
- Default config assigns `coder` and `fixer` the **same** model, since the
  write→verify→repair cycle alternates between them most often.
- The UI surfaces a `swap` marker row in the timeline whenever a reload occurs, so
  unexplained multi-second gaps are always attributable.

### 10.1 The two enum junctions

The only places the model influences control flow, both schema-constrained:

1. **After a failed verify:**
   `{"action": "patch_file" | "add_file" | "give_up", "target": str, "reason": str}`
2. **After all steps complete:**
   `{"complete": bool, "missing": [str]}` — at most one extra round of steps.

## 11. Verify and repair

`core/runner.py` executes commands with: an allowlist of executables, cwd jailed to
`sessions/<id>/workspace/`, a wall-clock timeout (default 120s), an output cap
(default 64 KB, head+tail retained), and no shell interpolation.

Default allowlist: `python`, `py`, `pytest`, `node`, `npm`, `npx`, `tsc`, `ruff`,
`git`. Editable in settings.

Check sets by detected language:
- **Python** — `python -m py_compile <files>`; `python -m pytest -x -q` when tests
  exist; `ruff check` when available
- **JS/TS** — `node --check <files>`; `npx tsc --noEmit` when a tsconfig exists;
  `npm test` when scripted
- **Data** — parse `.json` / `.yaml` / `.toml`
- **Docs** — heading structure, internal anchor resolution, unterminated fences

Repair context is deliberately starved: the failing command, the last ~60 lines of
stderr, and the single file implicated by the traceback plus its symbol context.
Output is a SEARCH/REPLACE block with whole-file rewrite as fallback. Capped at 3
attempts per step; on exhaustion the step is marked `failed` and the run continues.
One bad file must not kill the project.

## 12. Doc mode

Same machinery, different leaves. `write_section` instead of `write_file`; an
outline instead of a file plan; structural validation instead of pytest. Sections
are assembled into a single document at package time. Identical no-truncation
guarantees.

## 13. Persistence

```
sessions/<ulid>/
  session.json        title, created/updated, role config, status, token totals
  plan.json           the DAG, rewritten on every status change
  events.jsonl        append-only; the SSE replay log
  workspace/          the generated project
  artifacts/          zips and assembled documents
  calls/<step_id>.json   exact prompt sent + raw response received
```

`calls/` powers a per-step inspector in the UI. Seeing precisely what the model was
shown is the most useful debugging affordance when tuning local models, and it
costs nothing to record.

Resume: on load, any step in `running` is reset to `pending`, and execution
restarts at the first incomplete step.

## 14. Server API

REST:

```
GET    /api/models                 tags + per-model registry info (ctx, capabilities)
GET    /api/models/loaded          /api/ps passthrough
GET    /api/sessions               list
POST   /api/sessions               create
GET    /api/sessions/{id}          session + plan
POST   /api/sessions/{id}/run      start or resume
POST   /api/sessions/{id}/stop     cooperative cancel
PATCH  /api/sessions/{id}          rename, star, role config
DELETE /api/sessions/{id}
GET    /api/sessions/{id}/files    workspace tree
GET    /api/sessions/{id}/file     one file's content
GET    /api/sessions/{id}/diff     server-side difflib hunks + word ranges
GET    /api/sessions/{id}/call/{step_id}   inspector payload
GET    /api/sessions/{id}/artifact.zip     download
GET    /api/settings   |   PUT /api/settings
```

SSE at `GET /api/sessions/{id}/events?from=<n>` replaying `events.jsonl` from an
offset, then live. Event kinds:
`session.status`, `plan.update`, `step.start`, `step.token`, `step.thinking`,
`step.meta`, `step.truncated`, `step.artifact`, `step.end`, `term.line`,
`context.degraded`, `ollama.status`, `run.done`, `error`.

## 15. UI

Specified in full by the UI design pass; encoded directly as
`forge/server/static/css/tokens.css` rather than duplicated here. Summary of the
binding decisions:

- **Three-column console**: session rail | run timeline | workbench, with a fixed
  64px **instrument bar** across the bottom of the viewport.
- **The transcript and the plan timeline are the same column.** The orchestrator is
  deterministic; there is no separate conversation to preserve.
- **The DAG renders as a linear timeline with a dependency gutter**, not a node-link
  graph. Steps execute one at a time, so execution order is a line.
- **The context gauge is the signature element** — never scrolls, never collapses.
  Segmented fill shows *what* is eating the window. Above 75% the fill is replaced
  by an ironbow thermal gradient, so the bar visibly heats up.
- **Colour semantics in one sentence: magenta means tokens are burning right now.**
  `--brand` and `--st-run` are the same colour by design.
- Status is carried by **glyph shape first, colour second** — the app must remain
  usable under `filter: grayscale(1)`.
- Truncation alarm is multi-channel and **survives the moment**: instrument-bar
  topline pulse, hatch texture on the output bar, a persistent `⚠ continued ×2`
  badge on the step row, and a transcript row naming the fix.
- Syntax highlighting is a hand-rolled ~140 LOC sticky-regex tokenizer over eleven
  grammars with nine shared token classes. No vendored library.
- Diffs are computed server-side with stdlib `difflib`, including word-level
  intra-line ranges.
- Fonts are Windows 11 system faces only: Bahnschrift SemiCondensed for machine
  signage, Segoe UI Variable's three optical sizes for UI, Cascadia Mono for code.

## 16. Testing

- A **fake Ollama server** (FastAPI stub) that can be told to: truncate at N tokens,
  emit `<think>` spam, produce malformed or unterminated fences, return
  schema-invalid JSON, stall, and return 500s. The guard, continuation loop, fence
  parser, budget calculator and orchestrator are all tested against it with no GPU.
- Unit tests for `symbols.py` against fixture files.
- Runner tests for allowlist rejection, timeout, output capping, path-escape.
- One live smoke test against real `llama3.1:8b`, marked and skippable.

## 17. Risks

| risk | mitigation |
|---|---|
| Planner emits an unusable plan | schema validation + one bounded re-plan, then surface to user |
| Model ignores fences entirely | defensive parser + one retry with a stricter shot, then fail the step |
| Symbol index too lossy for tight coupling | `needs_full` escape hatch in the plan |
| Model reload thrash between roles | sequential execution, `keep_alive`, role-model dedupe |
| Rigidity vs. B-style agents | future `freeform` step: a bounded B-loop inside one boxed step |
| 27B model too slow on this box | per-role model choice makes the big model optional |

## 18. Milestones

1. `llm/` + `protocol/` + fake Ollama server + tests — the guard proven in isolation
2. `core/` spine: sessions, plan, orchestrator, context assembler, symbols
3. verify + repair + runner
4. `server/` REST + SSE
5. web UI
6. doc mode
7. live smoke test against real models, tuning pass

---

## 19. Verified Ollama API constraints (0.32.15)

Empirically probed against the live local server. These are load-bearing facts, not
recommendations — several contradict the public docs at `docs.ollama.com/api`.

**19.1 Oversized prompts are silently truncated.** A prompt exceeding `num_ctx`
returns HTTP 200 with `done_reason: "stop"` and a `prompt_eval_count` of exactly
`num_ctx/2 + 2`. Measured: 2048->1026, 4096->2050, 8192->4098. Half the window is
discarded with no signal. **Always send `truncate: false`**, which converts this into
HTTP 400 `{"type": "exceed_context_size_error", "n_prompt_tokens", "n_ctx"}`. The
error body is a JSON string nested inside the `error` field — double-parse required.

**19.2 `shift` defaults to true and slides the window mid-generation.** Long
generations silently evict their own instructions and earlier output. **Send
`shift: false`** to get a clean `done_reason: "length"` at the wall instead, which is
then resumable via prefill.

**19.3 Default `num_ctx` is not a constant.** `OLLAMA_CONTEXT_LENGTH` defaults to
"4k/32k/256k based on VRAM"; 4096 observed here. Code assuming either the old 2048 or
a fixed 4096 is wrong. Read `context_length` from `/api/ps` after load.

**19.4 `num_ctx` is load-time.** Changing it reloads the model even if already
resident (4.7s measured). Also load-time: `num_batch`, `num_gpu`, `main_gpu`,
`use_mmap`, `num_thread`. Everything else is free to vary per request.

**19.5 `/api/tags` capabilities are incomplete.** Both local qwen35 models report
`["completion","vision"]` from `/api/tags` but `["tools","thinking","completion","vision"]`
from `/api/show`. `tools` and `thinking` are missing. **Route only on `/api/show`.**
`/api/show` also returns ~40KB of `tensors` regardless of `verbose` — strip it.

**19.6 Removed options are silently ignored.** `mirostat*`, `low_vram`, `use_mlock`,
`numa`, `f16_kv`, `logits_all`, `vocab_only` no longer exist in `Options`. Unknown
keys are ignored silently; **wrong types return HTTP 500, not 400** — retry logic
keyed on 5xx will loop forever on a client-side typo.

**19.7 `num_predict: 0` means "unset", not "zero tokens".** Must always be > 0.

**19.8 Assistant prefill works and is the continuation mechanism.** A trailing
`{"role": "assistant", "content": ...}` in `/api/chat` causes the template to omit the
closing turn token, and the model resumes mid-sequence. The response contains only
the continuation. Preferred over `/api/generate` with `raw: true`, which hard-codes
one family's control tokens. On the qwen35 template an empty `<think></think>` is
auto-injected before the prefill when `think` is false — which is what we want.

**19.9 Structured output is grammar-enforced and reliable**, including nested objects,
arrays of objects, `enum`, and `additionalProperties` — flawless adherence observed on
an 8B Q4_K_M. Two traps:
- **`minItems` without `maxItems` causes runaway generation.** The grammar forbids
  closing the array early, and past the minimum the model has no incentive to stop.
  Every `minItems` in `protocol/schemas.py` must be paired with a `maxItems`.
- **`enum` forces a confident lie** rather than failing when no member is correct.
  Every enum must include an escape-hatch member (`"unknown"` / `"other"`).
- Schema output plus a low `num_predict` yields unparseable truncated JSON. Check
  `done_reason` before parsing, always.

**19.10 `"<think>"` is in both qwen35 models' stop list.** A literal `<think>` emitted
into normal content halts generation. Relevant when generating code or docs that
discuss the tag — the fence parser must treat an unexpected early stop as a failure,
not a complete artifact.

**19.11 Tool calling returns parsed argument objects**, not JSON strings, and arrives
whole in a single stream chunk. Reliability note: structure is sound (template
enforced) but selection is not — an optional `enum` parameter was hallucinated when
never requested. Prefer `format` + JSON Schema over tool calling anywhere structure
must be guaranteed. Keep any tool set under ~5 entries; llama-family templates inline
the full schema into the last user message on every turn.

**19.12 `_debug_render_only: true`** returns the exact rendered prompt without running
inference — free and instant. Wire it into the step inspector; it is the fastest way
to diagnose a template-level problem.

**19.14 `num_predict: -1` is not infinite.** Ollama clamps open-ended generation to
`10 × num_ctx`. Always set a finite, attributable value.

**19.15 Prefill is template-dependent — VERIFY PER MODEL.** Continuation works because
the template suppresses the end-of-turn token when the assistant message is last
(`{{ if not $last }}`). Ollama's **fallback templates for imported GGUFs unconditionally
append the generation prompt, which silently breaks prefill into a double assistant
turn.** Both local qwen35 models are `hf.co/...` GGUF imports, so this must be checked
before trusting the continuation loop:
`ollama show --template <model>` and look for the `not $last` guard. If absent, fall
back to `/api/generate` with `raw: true` and a prompt built from `_debug_render_only`.
Also: never send two adjacent assistant messages — Ollama merges same-role messages
with `"\n\n"`. Concatenate client-side.

**19.13 Local model facts.** Both `Ornith-1.5-9B` and `Qwen3.8-27B` are architecture
`qwen35`, **262,144 max context**, capabilities `tools`/`thinking`/`completion`/`vision`,
**Jinja2** templates. `llama3.1:8b` is 131,072 context, `tools` only, no thinking, Go
template. Quantization is reported as `"unknown"` by `/api/tags` and correctly as
`Q4_K_M` by `/api/show`.

**19.17 Prefill echo is template-dependent — NEVER blindly concatenate.** Verified on
this machine with a nonsense prefill marker the model could not invent:

| model | template | prefill `"XYZZY_ red, blue,"` returns |
|---|---|---|
| `llama3.1:8b` | Go | `" yellow"` — continuation only |
| `Ornith-1.5-9B` | Jinja | `"XYZZY_ red, blue, yellow"` — **echoes the prefill** |
| `Qwen3.8-27B` | Jinja | same as Ornith |

Both primary local models echo. `accumulated += response.text` — the algorithm aider
uses and the obvious one — would **duplicate the entire accumulated file on every
continuation round**. A 400-line file continued three times becomes unusable garbage,
and the corruption is silent because the fence parser still sees a well-formed file.

The guard must stitch by overlap detection, never by concatenation:

```python
def stitch(accumulated: str, new: str) -> str:
    if not accumulated:
        return new
    if new.startswith(accumulated):        # full echo
        return new
    for n in range(min(len(accumulated), len(new)), 0, -1):
        if new.startswith(accumulated[-n:]):   # partial overlap
            return accumulated + new[n:]
    return accumulated + new               # no echo
```

This is correct for all three cases and requires no per-model configuration. It is
tested against a fake server scripted to echo and to not echo.

**19.16 Resume from text, never from token IDs.** Tokenization boundary drift means a
prefix tokenized separately from its continuation puts orders of magnitude less
probability on the correct next token. Sending a string forces re-tokenization of the
whole prefix, aligning the boundary by construction. Never use the deprecated
`context` array.

---

## 20. Corrections from the prior-art survey

Three decisions in this spec were wrong or under-specified. Recorded here rather than
silently patched, because the evidence matters.

**20.1 Repair must NOT default to SEARCH/REPLACE.** §11 specified a SEARCH/REPLACE
block with whole-file fallback. The measured asymmetry says invert it. Diff-XYZ
(Qwen2.5-Coder family) found a 32B model *applies* diffs at 0.85 EM but *generates*
them at **0.24 EM**; a 7B generates at **0.03**. Aider's leaderboard has Qwen3-32B at
**83.6% well-formed edits** on `diff` — compounded over a 20-step plan that is a 2.6%
chance of a clean run. Aider's own default edit format for an unrecognised model is
`whole` for exactly this reason.

Revised ladder for `repair`: **whole-file rewrite is the default** for any file under
`MAX_FILE_LINES`. Exact-string `old_string`/`new_string` replacement is the option for
larger files, applied through a fallback ladder — exact → line-trimmed →
block-anchor (3+ lines, first/last as anchors) → whitespace-normalised → Unicode
canonicalised (smart quotes and NBSP back to ASCII, which small models emit often).
Never trust line numbers.

**20.2 Add a thinking-token budget with abort-and-retry.** §7.3 gates `think` on
capability but does not bound it once enabled. `little-coder` — the strongest datapoint
in the survey, taking a **9B model from 19.11% to 45.56% on Aider Polyglot through
scaffold changes alone, same model** — caps thinking at **2,048 tokens**, and on
overflow aborts, re-injects the partial reasoning as context, and retries with thinking
disabled. That fires ~0.9 times per exercise. The planner is the only role with
thinking on, so this is one guard in one place.

**20.3 Two invariants the survey says are non-negotiable**, both cheap:
- **Write-guard:** refuse to write a file that already exists; redirect to edit. In
  `little-coder` this fired on **57% of exercises** — a small model tries to clobber
  working code more than half the time.
- **Read-before-edit:** refuse to edit a file not read in this step, so the edit is
  against the file's exact current text. Fired on 100% of exercises.

**20.4 What the survey validates.** Whole-file writes over model-generated diffs;
symbol/interface extraction over file bodies (aider's repo map, Roo's tree-sitter
folded context); fenced text over code-in-JSON (four independent confirmations —
aider measured *every* model worse with code in JSON, and strict mode did not help);
deterministic verification over a "verifier agent"; a 2-3 attempt repair budget
(self-repair gains are front-loaded and plateau after two rounds); and one loop with
role-specialised prompts rather than conversing agents (MAST: 1,600+ traces, 14 failure
modes, >50% of ChatDev's tokens spent on inter-agent chatter, ~131 LOC average output).
