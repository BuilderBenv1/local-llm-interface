"""Mixture-of-Agents as a facade: a virtual model in the fleet.

A 'moa:<name>' engine looks like any other model id. Behind it, one turn
becomes N+1 calls: the prompt fans out to the reference models in parallel
(bounded by max_parallel), then the aggregator gets the original
conversation plus every candidate response and synthesises the one answer
the caller sees. Single proposer->aggregator layer, deliberately - the
published gains of deeper stacks do not survive small local models, and a
mixture that contains a mixture is refused at insert time.

Two hard rules keep the facade honest:

  * Tool-calling turns bypass it. A committee cannot share one tool loop -
    whose call would run? - so a request that carries tools goes to the
    aggregator model alone, exactly as configured.
  * Every call is logged to moa_calls with tokens, latency and cost (USD
    where the transport reports it), tied by group_id, so the mixture's
    true cost is always comparable against a single-model run.

References and aggregator may live on any transport: bare names run on the
local Ollama engine, 'claude:'/'kimi:' members go through their CLIs with
the conversation flattened to one prompt. Only the aggregator streams;
the references work in silence.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Callable

from forge import claude_code
from forge import kimi as kimimod
from forge.llm import Completion
from forge.routing.store import RoutingStore

PREFIX = "moa:"

# Tests point this at a temporary database; None means the real one.
DB_PATH: str | None = None

DEFAULT_TEMPLATE = """You have received several candidate responses to the \
same request, each written independently by a different model. Produce the \
single best response.

- Take what the candidates get right; drop their errors, filler and hedging.
- Where they disagree, decide. Do not present both sides unless the request
  asked for options.
- Never mention the candidates, the models, or this process.
- Answer the request directly, as if you were the only one asked.

{candidates}"""


def is_moa(model: str) -> bool:
    return str(model or "").startswith(PREFIX)


def hosted(model: str) -> bool:
    return claude_code.is_claude(model) or kimimod.is_kimi(model)


def _store() -> RoutingStore:
    return RoutingStore(DB_PATH) if DB_PATH else RoutingStore()


def config_for(model: str, store: RoutingStore | None = None) -> dict:
    name = str(model or "")[len(PREFIX):]
    own = store is None
    store = store or _store()
    try:
        config = store.moa_config(name)
    finally:
        if own:
            store.close()
    if config is None:
        raise ValueError(f"No mixture '{name}' is configured. "
                         f"'forge moa add' defines one.")
    return config


def _flatten(messages: list[dict]) -> str:
    """The conversation as one prompt, for transports that take only text."""
    parts = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        parts.append(content if role == "system"
                     else f"{role.upper()}: {content}")
    return "\n\n".join(parts)


async def _one(engine, member: str, messages: list[dict], *, num_ctx: int,
               num_predict: int, temperature: float,
               on_text: Callable[[str], None] | None = None,
               ) -> tuple[str, int | None, int | None, float | None,
                          Completion | None]:
    """(text, tokens_in, tokens_out, cost, raw completion) for one member,
    whatever its transport. Raises on failure; the caller records it."""
    if is_moa(member):
        raise RuntimeError(f"'{member}' is itself a mixture; single layer "
                           f"only.")
    if claude_code.is_claude(member):
        r = await claude_code.send(_flatten(messages), model=member,
                                   on_text=on_text)
        if r.error:
            raise RuntimeError(r.error)
        return (r.text, r.input_tokens or None, r.output_tokens or None,
                r.cost_usd or None, None)
    if kimimod.is_kimi(member):
        r = await kimimod.send(_flatten(messages), model=member,
                               on_text=on_text)
        if r.error and not r.text:
            raise RuntimeError(r.error)
        return r.text, None, None, None, None
    completion = await engine.chat(
        member, messages, num_ctx=num_ctx, num_predict=num_predict,
        temperature=temperature, think=False, on_text=on_text)
    return (completion.text, completion.prompt_tokens,
            completion.output_tokens, 0.0, completion)


async def chat(engine, model: str, messages: list[dict], *,
               num_ctx: int = 16384, num_predict: int = 2048,
               temperature: float = 0.3,
               on_text: Callable[[str], None] | None = None,
               requested_by: str = "", store: RoutingStore | None = None,
               **_ignored: Any) -> Completion:
    """One mixture turn, call-compatible with Engine.chat.

    The returned Completion carries the aggregator's text and the WHOLE
    group's token totals, so a run's cost accounting reflects what was
    actually spent; moa_cost / moa_group ride along as extra attributes.
    """
    own_store = store is None
    store = store or _store()
    try:
        config = config_for(model, store)
        refs: list[str] = json.loads(config["reference_models"])
        group = uuid.uuid4().hex
        semaphore = asyncio.Semaphore(max(1, int(config["max_parallel"])))
        totals = {"in": 0, "out": 0, "cost": 0.0}

        async def call(member: str, role: str, member_messages: list[dict],
                       stream: Callable[[str], None] | None = None,
                       ) -> tuple[bool, str, Completion | None]:
            started = time.time()
            try:
                text, t_in, t_out, cost, raw = await _one(
                    engine, member, member_messages, num_ctx=num_ctx,
                    num_predict=num_predict, temperature=temperature,
                    on_text=stream)
                ok, error = bool(text.strip()), ""
                if not ok:
                    error = "returned nothing"
            except Exception as e:                              # noqa: BLE001
                text, t_in, t_out, cost, raw = "", None, None, None, None
                ok, error = False, str(e)
            store.log_moa_call(
                group_id=group, moa=model, role=role, model=member, ok=ok,
                tokens_in=t_in, tokens_out=t_out, cost=cost,
                latency_ms=round((time.time() - started) * 1000, 1),
                error=error, requested_by=requested_by)
            totals["in"] += t_in or 0
            totals["out"] += t_out or 0
            totals["cost"] += cost or 0.0
            return ok, text, raw

        async def propose(member: str) -> tuple[str, bool, str]:
            async with semaphore:
                ok, text, _ = await call(member, "reference", messages)
                return member, ok, text

        proposals = await asyncio.gather(*(propose(r) for r in refs))
        candidates = [(m, text) for m, ok, text in proposals if ok]
        if not candidates:
            failed = ", ".join(m for m, ok, _ in proposals if not ok)
            raise RuntimeError(
                f"Every reference model of '{model}' failed ({failed}); "
                f"there is nothing to aggregate.")

        block = "\n\n".join(f"--- candidate {i} ---\n{text.strip()}"
                            for i, (_, text) in enumerate(candidates, 1))
        last_user = next((m["content"] for m in reversed(messages)
                          if m.get("role") == "user"), "")
        # {prompt} first: a candidate's text may itself contain the literal
        # string "{prompt}", and it must survive untouched.
        instruction = (config["template"]
                       .replace("{prompt}", last_user)
                       .replace("{candidates}", block))
        agg_messages = [*messages, {"role": "user", "content": instruction}]
        ok, text, raw = await call(config["aggregator"], "aggregator",
                                   agg_messages, stream=on_text)
        if not ok:
            raise RuntimeError(
                f"The aggregator '{config['aggregator']}' of '{model}' "
                f"failed; {len(candidates)} candidate responses were "
                f"gathered but not synthesised.")

        completion = Completion(
            text=text, model=model,
            prompt_tokens=totals["in"], output_tokens=totals["out"],
            truncated=bool(raw and raw.truncated),
            context_wall=bool(raw and raw.context_wall))
        completion.moa_group = group          # extra attributes, for callers
        completion.moa_cost = round(totals["cost"], 6)
        completion.moa_candidates = len(candidates)
        return completion
    finally:
        if own_store:
            store.close()
