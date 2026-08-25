# Forge

A local, offline, Claude-Code-style build system for Ollama models.

**Status: design complete, implementation not started.** This repo currently contains
the design spec and the implementation plan. No code yet.

---

## The problem

Driving a local model the way you drive a cloud chat model produces this:

```
User -> one huge prompt -> LLM -> 50k tokens of reasoning + code -> CUT OFF
```

Three independent causes stack, and none of them are fixed by better prompting:

1. **The context window is smaller than it looks.** Ollama applies a modest default
   `num_ctx` (4096 on a 24GB box) when the caller does not set one. A model
   advertising 262,144 tokens runs in a 4k window.
2. **Reasoning-tuned models spend the budget before the deliverable.** Qwen3-family
   models think by default. Given one large task, thinking is unbounded and competes
   with the answer for the same generation budget.
3. **Truncation is invisible.** Ollama reports `done_reason: "length"` in the final
   stream chunk. Naive clients discard it, so a cut-off file is indistinguishable
   from a finished one.

There is also a fourth, worse one that turned up while researching this: **Ollama
silently truncates any oversized prompt to `num_ctx/2 + 2` tokens** and returns HTTP
200 with `done_reason: "stop"`. Half the window, discarded, with no signal. There is
an undocumented `truncate: false` flag that turns it into a machine-readable 400.

## The approach

Python owns the control flow. The model is called as a pure function that fills one
leaf at a time.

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

Every step's prompt is assembled fresh from a project brief, that file's contract, and
a **symbol index of every file written so far — signatures only, never bodies**. The
result is roughly 1,200-2,500 tokens per call whether the project has 3 files or 40.
The transcript is never replayed. That is the whole trick.

## Why not a ReAct tool-calling agent

Because that is what most tools do, and it is what fails here. A ReAct loop works for
Claude Code, Cline and aider because four things are true at once: a 200k-1M context
window absorbs a monotonically growing transcript, prompt caching makes re-sending it
free, function calling is reliable, and the model is trained for agentic restraint.

A Q4 9B-27B model has none of the four. **Forge is that architecture with the context
management moved out of the model's head and into Python**, because the model cannot
do that job itself.

The evidence is direct: `little-coder` took a **9B model from 19.11% to 45.56% on
Aider Polyglot through scaffold changes alone — same model**. Aider's own leaderboard
has Qwen3-32B at 40.0%. The scaffold is worth more than doubling the model.

## Documents

| | |
|---|---|
| [Design spec](docs/superpowers/specs/2026-08-25-forge-design.md) | Architecture, the guard, the context assembler, and §19 — sixteen empirically verified Ollama 0.32.x constraints, several of which contradict the public docs |
| [Implementation plan](docs/superpowers/plans/2026-08-25-forge.md) | 24 TDD tasks. Tasks 1-8 carry complete implementations and test suites |

## Target environment

Windows 11, Python 3.14, Ollama 0.32.15. Dependencies are capped at `fastapi`,
`uvicorn`, `httpx`, `pytest`, `pytest-asyncio`. The frontend has **zero** dependencies:
no CDN, no npm, no build step, no network egress.
