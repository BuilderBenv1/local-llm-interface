"""Register what this machine can actually reach as engine profiles.

Discovery is live - the Ollama model list, the Claude and Kimi catalogues -
so the model names end up as rows, never as literals in routing code. What IS
in this file is per-ADAPTER knowledge: rough context windows, whether a
transport bills per token, a starting prior for capability. Those are
properties of a transport, not of any one model, and every one of them is a
seed the operator can overrule per-row with plain SQL afterwards (see
docs/routing.md). A deprecated engine is never resurrected by a re-seed.

Run it directly:  python -m forge.routing.seed
"""
from __future__ import annotations

import asyncio
import json

from forge import claude_code, kimi as kimimod, moa
from forge.llm import Engine
from forge.routing.store import DB_PATH, RoutingStore

# Starting profiles per transport. Priors are deliberately mild: they decide
# early routing, then wash out as routing_outcomes accumulates real evidence.
ADAPTER_SEEDS: dict[str, dict] = {
    "ollama": {
        "cost_per_call": 0.0,          # local marginal cost; latency is learned
        "priors": {},                  # capability priors come from /api/show below
    },
    "claude": {
        "context_window": 200_000,
        "supports_tools": 1,
        "supports_thinking": 1,
        "latency_first_ms": 4000.0,    # a CLI subprocess round-trip, observed
        "priors": {"coding": 0.8, "reasoning": 0.8, "tool_calling": 0.8,
                   "long_context": 0.8, "writing": 0.75, "summarisation": 0.75,
                   "general": 0.75},
    },
    "kimi": {
        "context_window": 128_000,
        "supports_tools": 1,
        "latency_first_ms": 6000.0,    # does not stream; arrives in one frame
        "priors": {"coding": 0.7, "reasoning": 0.7, "tool_calling": 0.65,
                   "long_context": 0.7, "writing": 0.65, "summarisation": 0.65,
                   "general": 0.65},
    },
}


async def sync(store: RoutingStore, engine: Engine | None = None) -> dict:
    """Upsert a row per reachable engine; disable rows that went away.

    Returns {"registered": [...], "disabled": [...]} for reporting.
    """
    registered: list[str] = []
    disabled: list[str] = []
    present: set[str] = set()

    # ---- local models, straight from Ollama ------------------------------
    engine = engine or Engine()
    local_ok = await engine.available()
    installed = []
    if local_ok:
        try:
            installed = await engine.installed_models()
        except Exception:                                       # noqa: BLE001
            installed = []
    for name in installed:
        try:
            info = await engine.info(name)
        except Exception:                                       # noqa: BLE001
            continue
        store.upsert_engine(
            name, adapter="ollama", label=name,
            context_window=info.max_context,
            supports_tools=int("tools" in info.capabilities),
            supports_thinking=int("thinking" in info.capabilities),
            cost_per_call=0.0, status="enabled")
        # A capability set read from /api/show is worth a mild prior bump.
        if "thinking" in info.capabilities:
            store.set_capability(name, "reasoning", 0.6, "seed: thinking capability")
        if "tools" in info.capabilities:
            store.set_capability(name, "tool_calling", 0.6, "seed: tools capability")
        present.add(name)
        registered.append(name)

    # ---- hosted CLIs, from their own catalogues --------------------------
    for module, available in ((claude_code, claude_code.available()),
                              (kimimod, kimimod.available())):
        for entry in module.catalogue():
            adapter = entry["engine"]
            seeds = dict(ADAPTER_SEEDS.get(adapter, {}))
            priors = seeds.pop("priors", {})
            store.upsert_engine(
                entry["name"], adapter=adapter, label=entry["label"],
                status="enabled" if available else "disabled", **seeds)
            for task_type, prior in priors.items():
                if store.prior(entry["name"], task_type) is None:
                    store.set_capability(entry["name"], task_type, prior,
                                         f"seed: {adapter} adapter default")
            if available:
                present.add(entry["name"])
                registered.append(entry["name"])
            else:
                disabled.append(entry["name"])

    # ---- MoA virtual engines ---------------------------------------------
    # The default mixture, wired once: local models propose, a mid-tier
    # hosted model aggregates. Only when nothing is configured yet and the
    # machine can actually run it - never recreated after a remove.
    if not store.moa_configs():
        aggregator = ""
        if claude_code.available():
            aggregator = "claude:sonnet"
        elif kimimod.available():
            entries = kimimod.catalogue()
            aggregator = entries[0]["name"] if entries else ""
        if aggregator and len(installed) >= 2:
            store.add_moa("default", reference_models=installed[:3],
                          aggregator=aggregator,
                          template=moa.DEFAULT_TEMPLATE)

    # One engine row per mixture, adapter 'moa': the fleet sees a virtual
    # model and the orchestrator never learns there is a committee behind
    # it. Usable = at least one reference and the aggregator are enabled.
    by_id = {r.engine_id: r for r in store.engines()}
    config_ids = set()
    for config in store.moa_configs():
        engine_id = f"moa:{config['name']}"
        config_ids.add(engine_id)
        refs = json.loads(config["reference_models"])
        members = [*refs, config["aggregator"]]
        contexts = [by_id[m].context_window for m in members if m in by_id]
        usable = (config["aggregator"] in by_id
                  and by_id[config["aggregator"]].status == "enabled"
                  and any(m in by_id and by_id[m].status == "enabled"
                          for m in refs))
        store.upsert_engine(
            engine_id, adapter="moa", label=f"MoA {config['name']}",
            context_window=min(contexts) if contexts else 8192,
            status="enabled" if usable else "disabled")
        if usable:
            present.add(engine_id)
            registered.append(engine_id)
        else:
            disabled.append(engine_id)
    # A mixture whose config was removed keeps its history but stops routing.
    for row in store.engines(status="enabled"):
        if row.adapter == "moa" and row.engine_id not in config_ids:
            store.set_status(row.engine_id, "disabled")
            disabled.append(row.engine_id)

    # ---- anything registered earlier that is now unreachable -------------
    for row in store.engines(status="enabled"):
        if row.engine_id in present:
            continue
        if row.adapter == "ollama" and local_ok:
            store.set_status(row.engine_id, "disabled")      # uninstalled
            disabled.append(row.engine_id)
        elif row.adapter == "ollama" and not local_ok:
            pass          # Ollama itself is down; that is temporary, not news
    return {"registered": registered, "disabled": disabled}


def main() -> int:
    store = RoutingStore()
    engine = Engine()

    async def go() -> dict:
        try:
            return await sync(store, engine)
        finally:
            await engine.aclose()

    result = asyncio.run(go())
    print(f"routing store: {DB_PATH}")
    if result["registered"]:
        print("registered/refreshed:")
        for name in result["registered"]:
            print(f"  {name}")
    if result["disabled"]:
        print("disabled (unreachable):")
        for name in result["disabled"]:
            print(f"  {name}")
    if not result["registered"]:
        print("nothing reachable: is Ollama running, or a CLI installed?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
