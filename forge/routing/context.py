"""How much of the conversation a call carries: a routing choice like any other.

The router used to answer "which engine". It now also answers "with what
context": the full transcript, only the last few turns, or a rolling summary
plus the last few. Which one is set per task type in config; with nothing
configured every task gets `full`, which is exactly the behaviour before
this existed.

Claude and Kimi keep their own transcripts server-side - Forge only ever
sends them the new message - so their strategy is always `engine_session`
and none of this applies to them.
"""
from __future__ import annotations

from dataclasses import dataclass

from forge import config

STRATEGIES = ("full", "trimmed", "summary")
HOSTED = ("claude", "kimi")


@dataclass(frozen=True)
class ContextPlan:
    strategy: str = "full"
    turns: int = 6                 # exchanges kept verbatim by trimmed / summary
    note: str = ""                 # why this is not what config asked for, if so


def plan(task_type: str, adapter: str = "ollama",
         supported: tuple[str, ...] = STRATEGIES) -> ContextPlan:
    """The context strategy for this task on this kind of engine.

    `supported` is what the calling surface can actually run. A strategy it
    cannot run falls back to `full` and says so, rather than being recorded
    as something that did not happen."""
    if adapter in HOSTED:
        return ContextPlan("engine_session")
    entry = (config.get("context.task_types") or {}).get(task_type or "unknown")
    if not entry:
        return ContextPlan("full")
    if isinstance(entry, str):
        entry = {"strategy": entry}
    strategy = str(entry.get("strategy") or "full")
    try:
        turns = max(1, int(entry.get("turns", 6)))
    except (TypeError, ValueError):
        turns = 6
    if strategy not in STRATEGIES:
        return ContextPlan("full", turns, f"'{strategy}' is not a context strategy")
    if strategy not in supported:
        return ContextPlan("full", turns, f"'{strategy}' is not supported here")
    return ContextPlan(strategy, turns)
