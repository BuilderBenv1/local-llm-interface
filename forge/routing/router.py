"""Model-aware routing: which engine should run this task.

The router holds no opinions of its own about any particular engine. Every
input to a decision - who exists, what they are good at, what they cost, how
they have actually performed - comes from the store, and the recipe that
combines those signals is itself data (routing_weights / routing_config).
Adding an engine is an INSERT; retiring one is a status change; retuning the
trade-offs is an UPDATE. None of it is a code edit here.

A decision is never silent. The winner is logged with the full per-candidate
breakdown, and when nothing is eligible the error says exactly which engines
were considered and why each one was excluded - because a router that quietly
falls back to a favourite is just hardcoding with extra steps.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from forge.routing.context import ContextPlan, plan as plan_context
from forge.routing.store import EngineRow, RoutingStore

# Named effort tiers, mapped onto the complexity scale the weights understand.
# The tiers are a convenience for task authors; the router itself only ever
# sees the number.
EFFORT = {"low": 0.2, "medium": 0.5, "high": 0.85}


class NoEligibleEngine(RuntimeError):
    """No registered engine can take this task. Loud and specific on purpose:
    the message lists every engine considered and the reason it was excluded,
    so the fix (install, enable, register, shrink the task) is readable
    straight off the error."""


@dataclass(frozen=True)
class TaskSpec:
    """The declared shape of a task, before dispatch."""
    task_type: str                        # must exist in task_types
    complexity: float = 0.5               # 0 trivial .. 1 hardest
    context_tokens: int = 4096            # prompt + expected output, estimated
    needs_tools: bool = False             # native tool-calling required
    adapters: tuple[str, ...] = ()        # transports the call site can execute;
                                          # empty means any
    requested_by: str = ""                # run/node/chat id, for the audit trail
    prompt_version: str = ""              # hash of the system prompt + template
    contexts: tuple[str, ...] = ("full", "trimmed")   # strategies the caller can run

    def effort(self) -> float:
        return min(1.0, max(0.0, self.complexity))


@dataclass
class Decision:
    decision_id: str
    engine_id: str
    adapter: str
    score: float
    task: TaskSpec
    breakdown: dict = field(default_factory=dict)
    # Not just which engine, but how to call it: what context it carries and
    # which prompt it runs. Both land in the execution ledger.
    context: ContextPlan = field(default_factory=ContextPlan)
    prompt_version: str = ""


def complexity_of(value: str | float | None, default: float = 0.5) -> float:
    """Accept either a named tier or a number, from YAML or code."""
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return min(1.0, max(0.0, float(value)))
    name = str(value).strip().lower()
    if name in EFFORT:
        return EFFORT[name]
    try:
        return min(1.0, max(0.0, float(name)))
    except ValueError:
        raise ValueError(
            f"'{value}' is not a complexity. Use low, medium, high, "
            f"or a number between 0 and 1.")


class Router:
    def __init__(self, store: RoutingStore):
        self.store = store

    # ------------------------------------------------------------ routing --
    def route(self, task: TaskSpec) -> Decision:
        if task.task_type not in self.store.task_types():
            known = ", ".join(self.store.task_types()) or "none registered"
            raise NoEligibleEngine(
                f"'{task.task_type}' is not a registered task type "
                f"(known: {known}). Register it with add_task_type() rather "
                f"than routing blind.")

        candidates, excluded = self._eligible(task)
        if not candidates:
            # Still a hard failure for the caller - but also a capability gap
            # on the record, so discovery knows what to go looking for.
            gap_id = self.store.record_gap(
                task_type=task.task_type, reason="no_eligible_engine",
                complexity=task.effort(), context_tokens=task.context_tokens,
                detail=json.dumps({"excluded": excluded}))
            raise NoEligibleEngine(
                self._explain_empty(task, excluded)
                + f"\nCapability gap recorded ({gap_id}). "
                f"'forge routing discover --task-type {task.task_type}' "
                f"looks for candidates.")

        cfg = self.store.config()
        weights = self._effective_weights(task.effort())
        scored: list[tuple[float, EngineRow, dict]] = []
        for row in candidates:
            parts = self._signals(row, task, cfg)
            total_w = sum(weights.values()) or 1.0
            score = sum(weights[name] * parts[name] for name in weights) / total_w
            scored.append((score, row, parts))

        # Deterministic: score, then cheaper, then name - never arrival order.
        scored.sort(key=lambda s: (-s[0], self._cost_estimate(s[1], task) or 0.0,
                                   s[1].engine_id))
        best_score, best, best_parts = scored[0]

        # Eligible but weak across the board is a gap too. The task still
        # routes - a mediocre engine beats no engine - but the shortfall goes
        # on the record so discovery can look for something better.
        threshold = cfg.get("gap_quality_threshold", 0.0)
        if threshold and best_score < threshold:
            self.store.record_gap(
                task_type=task.task_type, reason="below_threshold",
                complexity=task.effort(), context_tokens=task.context_tokens,
                detail=json.dumps({
                    "threshold": threshold,
                    "best": {"engine_id": best.engine_id,
                             "score": round(best_score, 4)}}))

        breakdown = {
            "weights": weights,
            "candidates": [
                {"engine_id": r.engine_id, "score": round(s, 4),
                 "signals": {k: round(v, 4) for k, v in p.items()}}
                for s, r, p in scored],
            "excluded": excluded,
        }
        decision_id = self.store.record_decision(
            task_type=task.task_type, complexity=task.effort(),
            context_tokens=task.context_tokens, engine_id=best.engine_id,
            score=best_score, breakdown=json.dumps(breakdown),
            requested_by=task.requested_by)
        return Decision(decision_id=decision_id, engine_id=best.engine_id,
                        adapter=best.adapter, score=best_score, task=task,
                        breakdown=breakdown,
                        context=plan_context(task.task_type, best.adapter,
                                             task.contexts),
                        prompt_version=task.prompt_version)

    def record_outcome(self, decision: Decision, *, ok: bool,
                       quality: float | None = None, failure_kind: str = "",
                       detail: str = "", latency_ms: float | None = None,
                       tokens_in: int | None = None,
                       tokens_out: int | None = None,
                       cost: float | None = None) -> str:
        """Close the loop. Every recorded outcome shifts future reliability
        scores for this (engine, task type), so the router self-corrects."""
        return self.store.record_outcome(
            decision_id=decision.decision_id, engine_id=decision.engine_id,
            task_type=decision.task.task_type, ok=ok, quality=quality,
            failure_kind=failure_kind, detail=detail, latency_ms=latency_ms,
            tokens_in=tokens_in, tokens_out=tokens_out, cost=cost)

    # -------------------------------------------------------- eligibility --
    def _eligible(self, task: TaskSpec) -> tuple[list[EngineRow], list[dict]]:
        candidates: list[EngineRow] = []
        excluded: list[dict] = []
        for row in self.store.engines():
            reason = ""
            if row.status != "enabled":
                reason = f"status is '{row.status}'"
            elif task.adapters and row.adapter not in task.adapters:
                reason = (f"adapter '{row.adapter}' cannot be executed here "
                          f"(this call site runs: {', '.join(task.adapters)})")
            elif row.context_window < task.context_tokens:
                reason = (f"context window {row.context_window:,} is smaller "
                          f"than the {task.context_tokens:,} tokens needed")
            elif task.needs_tools and not row.supports_tools:
                reason = "does not support native tool calling"
            if reason:
                excluded.append({"engine_id": row.engine_id, "reason": reason})
            else:
                candidates.append(row)
        return candidates, excluded

    @staticmethod
    def _explain_empty(task: TaskSpec, excluded: list[dict]) -> str:
        head = (f"No engine can take this task "
                f"(type={task.task_type}, complexity={task.effort():.2f}, "
                f"context={task.context_tokens:,} tokens"
                + (", needs native tools" if task.needs_tools else "") + ").")
        if not excluded:
            return (head + " No engines are registered at all. Seed the "
                    "capability store first: python -m forge.cli routing seed")
        lines = [f"  - {e['engine_id']}: {e['reason']}" for e in excluded]
        return head + " Every registered engine was excluded:\n" + "\n".join(lines)

    # ------------------------------------------------------------ scoring --
    def _effective_weights(self, complexity: float) -> dict[str, float]:
        """weight * max(0, 1 + bias * (2c - 1)): positive bias grows with
        task complexity, negative bias shrinks. Documented in docs/routing.md
        and adjustable entirely through the routing_weights table."""
        out = {}
        for w in self.store.weights():
            factor = max(0.0, 1.0 + w["complexity_bias"] * (2 * complexity - 1))
            out[w["name"]] = w["weight"] * factor
        return out

    def _signals(self, row: EngineRow, task: TaskSpec,
                 cfg: dict[str, float]) -> dict[str, float]:
        window = int(cfg.get("outcome_window", 200))
        attempts, observed, seen_latency = self.store.observed(
            row.engine_id, task.task_type, window)

        # Reliability: a Beta-style blend of the seeded prior and what this
        # engine has actually done on this kind of task. The prior carries
        # smoothing_k pseudo-observations, so early failures move the score
        # without one bad run condemning an engine forever.
        prior = self.store.prior(row.engine_id, task.task_type)
        if prior is None:
            prior = cfg.get("default_prior", 0.5)
        k = cfg.get("smoothing_k", 6)
        reliability = (prior * k + observed * attempts) / (k + attempts)

        # Cost: unknown scores neutral; known cheaper scores higher.
        cost = self._cost_estimate(row, task)
        if cost is None:
            cost_score = 0.5
        else:
            scale = cfg.get("cost_scale", 0.05) or 1.0
            cost_score = 1.0 / (1.0 + cost / scale)

        # Latency: prefer what has been observed over what was seeded.
        latency = seen_latency if seen_latency is not None else row.latency_first_ms
        if latency is None:
            latency_score = 0.5
        else:
            scale = cfg.get("latency_scale", 8000) or 1.0
            latency_score = 1.0 / (1.0 + latency / scale)

        # Headroom: full marks at 2x the needed context, scaling down to the
        # eligibility floor at an exact fit.
        headroom = min(1.0, row.context_window / (2.0 * max(1, task.context_tokens)))

        return {"reliability": reliability, "cost": cost_score,
                "latency": latency_score, "headroom": headroom}

    @staticmethod
    def _cost_estimate(row: EngineRow, task: TaskSpec) -> float | None:
        """Expected USD for one call, from whichever cost fields are known."""
        parts: list[float] = []
        if row.cost_per_call is not None:
            parts.append(row.cost_per_call)
        if row.cost_in_per_mtok is not None:
            parts.append(row.cost_in_per_mtok * task.context_tokens / 1e6)
        if row.cost_out_per_mtok is not None:
            out_tokens = row.max_output_tokens or 2048
            parts.append(row.cost_out_per_mtok * out_tokens / 1e6)
        return sum(parts) if parts else None
