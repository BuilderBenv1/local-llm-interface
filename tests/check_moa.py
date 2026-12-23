"""Mixture-of-Agents: a virtual engine the orchestrator cannot tell apart.

What is pinned here, and why it matters:
  * the fan-out really is parallel and bounded by max_parallel
  * the aggregator sees the original conversation AND every candidate, and
    only its answer comes back - with the whole group's token totals
  * every call lands in moa_calls under one group_id, so a mixture's true
    cost is comparable against a single-model run
  * a failed reference is survivable and logged; a failed aggregator or a
    fully-failed fan-out fails loudly
  * tool turns bypass the mixture to the aggregator alone, and a hosted
    aggregator refuses tool turns in the harness with a usable message
  * seed registers 'moa:<name>' in the fleet, context-limited by its
    narrowest member, disabled when its members are
"""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forge.state as state                                        # noqa: E402

tmp = Path(tempfile.mkdtemp())
state.DB_PATH = tmp / "state.db"          # spillover et al. stay off the real db

from forge import claude_code, moa                                 # noqa: E402
from forge import kimi as kimimod                                  # noqa: E402
from forge.harness.agent import run_agent                          # noqa: E402
from forge.routing import RoutingStore                             # noqa: E402
from forge.routing import seed as routing_seed                     # noqa: E402
from forge.tools.base import ToolContext, ToolResult, ToolSpec     # noqa: E402

DB = tmp / "routing.db"
moa.DB_PATH = str(DB)
store = RoutingStore(DB)

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


class FakeCompletion:
    def __init__(self, text):
        self.text = text
        self.prompt_tokens = 10
        self.output_tokens = 5
        self.truncated = False
        self.context_wall = False


class FakeEngine:
    def __init__(self, replies, delay=0.0, fail=()):
        self.replies = replies            # model -> text | callable(messages)
        self.calls = []
        self.concurrent = 0
        self.max_concurrent = 0
        self.delay = delay
        self.fail = set(fail)

    async def chat(self, model, messages, **kw):
        self.calls.append(model)
        self.concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if model in self.fail:
                raise RuntimeError(f"{model} exploded")
            r = self.replies[model]
            return FakeCompletion(r(messages) if callable(r) else r)
        finally:
            self.concurrent -= 1


print("config validation")
try:
    store.add_moa("mix", reference_models=[], aggregator="agg",
                  template=moa.DEFAULT_TEMPLATE)
    check("empty references refused", False)
except ValueError:
    check("empty references refused", True)
try:
    store.add_moa("mix", reference_models=["a"], aggregator="agg",
                  template="no placeholder")
    check("template without {candidates} refused", False)
except ValueError as e:
    check("template without {candidates} refused", "{candidates}" in str(e))
try:
    store.add_moa("mix", reference_models=["a", "moa:other"],
                  aggregator="agg", template=moa.DEFAULT_TEMPLATE)
    check("nested mixture refused", False)
except ValueError as e:
    check("nested mixture refused", "Single layer" in str(e))
store.add_moa("mix", reference_models=["ref-a", "ref-b", "ref-c"],
              aggregator="agg", template=moa.DEFAULT_TEMPLATE)
check("config saved", store.moa_config("mix") is not None)

print("\nfan out, then one voice")
captured = {}


def agg_reply(messages):
    captured["messages"] = messages
    return "The best answer."


engine = FakeEngine({"ref-a": "Answer A", "ref-b": "Answer B",
                     "ref-c": "Answer C", "agg": agg_reply})
convo = [{"role": "system", "content": "S"},
         {"role": "user", "content": "What is X?"}]
completion = asyncio.run(moa.chat(engine, "moa:mix", convo,
                                  requested_by="chat-1"))
check("aggregator's text returned", completion.text == "The best answer.")
check("all references consulted",
      {"ref-a", "ref-b", "ref-c"} <= set(engine.calls))
agg_prompt = captured["messages"][-1]["content"]
check("aggregator got every candidate", "Answer A" in agg_prompt
      and "Answer B" in agg_prompt and "--- candidate 3 ---" in agg_prompt)
check("aggregator got the original conversation",
      captured["messages"][1]["content"] == "What is X?")
check("group token totals returned", completion.prompt_tokens == 40
      and completion.output_tokens == 20)
check("candidate count rides along", completion.moa_candidates == 3)

print("\nthe cost breakdown")
rows = store.moa_calls(moa="moa:mix")
check("one row per call", len(rows) == 4)
check("one group ties them", len({r["group_id"] for r in rows}) == 1)
roles = sorted(r["role"] for r in rows)
check("roles recorded", roles == ["aggregator", "reference", "reference",
                                 "reference"])
check("caller recorded", all(r["requested_by"] == "chat-1" for r in rows))

print("\nfailure is survivable, and logged")
engine = FakeEngine({"ref-a": "Answer A", "ref-c": "Answer C",
                     "agg": agg_reply}, fail={"ref-b"})
completion = asyncio.run(moa.chat(engine, "moa:mix", convo))
check("two candidates still aggregate", completion.moa_candidates == 2)
failed = [r for r in store.moa_calls(moa="moa:mix", limit=4) if not r["ok"]]
check("the failure is on the record", len(failed) == 1
      and "exploded" in failed[0]["error"])
engine = FakeEngine({}, fail={"ref-a", "ref-b", "ref-c"})
try:
    asyncio.run(moa.chat(engine, "moa:mix", convo))
    check("all-references failure is loud", False)
except RuntimeError as e:
    check("all-references failure is loud", "Every reference" in str(e))
engine = FakeEngine({"ref-a": "A", "ref-b": "B", "ref-c": "C"},
                    fail={"agg"})
try:
    asyncio.run(moa.chat(engine, "moa:mix", convo))
    check("aggregator failure is loud", False)
except RuntimeError as e:
    check("aggregator failure is loud", "aggregator" in str(e))

print("\nfan-out is bounded")
store.add_moa("narrow", reference_models=["r1", "r2", "r3", "r4"],
              aggregator="agg", template=moa.DEFAULT_TEMPLATE,
              max_parallel=2)
engine = FakeEngine({"r1": "1", "r2": "2", "r3": "3", "r4": "4",
                     "agg": "done"}, delay=0.02)
asyncio.run(moa.chat(engine, "moa:narrow", convo))
check("max_parallel respected", engine.max_concurrent <= 2,
      f"saw {engine.max_concurrent}")

print("\nthe harness cannot tell it is a committee")
engine = FakeEngine({"ref-a": "Answer A", "ref-b": "Answer B",
                     "ref-c": "Answer C", "agg": agg_reply})
ctx = ToolContext(workspace=tmp, run_id="run-7")
result = asyncio.run(run_agent(engine, "moa:mix", "You answer.",
                               "What is X?", [], ctx))
check("agent node got the aggregate", result.text == "The best answer.")
check("the moa id never reached a transport",
      "moa:mix" not in engine.calls)

print("\ntool turns bypass to the aggregator")


class NoopTool:
    spec = ToolSpec(name="noop", description="Does nothing.",
                    parameters={"type": "object", "properties": {},
                                "required": []})

    async def run(self, args, ctx):
        return ToolResult(True, output="ok")


store.add_moa("loc", reference_models=["ref-a"], aggregator="agg-local",
              template=moa.DEFAULT_TEMPLATE)
engine = FakeEngine({"agg-local": "Answered alone."})
result = asyncio.run(run_agent(engine, "moa:loc", "You answer.", "Hi.",
                               [NoopTool()], ctx))
check("aggregator answered alone", result.text == "Answered alone."
      and engine.calls == ["agg-local"])
store.add_moa("host", reference_models=["ref-a"],
              aggregator="claude:sonnet", template=moa.DEFAULT_TEMPLATE)
try:
    asyncio.run(run_agent(FakeEngine({}), "moa:host", "You answer.", "Hi.",
                          [NoopTool()], ctx))
    check("hosted aggregator refuses tool turns here", False)
except RuntimeError as e:
    check("hosted aggregator refuses tool turns here",
          "not a local model" in str(e))

print("\nseed puts the mixture in the fleet")
store.upsert_engine("ref-a", adapter="fake", context_window=8192)
store.upsert_engine("ref-b", adapter="fake", context_window=4096)
store.upsert_engine("ref-c", adapter="fake", context_window=16384)
store.upsert_engine("agg", adapter="fake", context_window=32768)


class FakeSeedEngine:
    async def available(self):
        return False


asyncio.run(routing_seed.sync(store, FakeSeedEngine()))
row = next(r for r in store.engines() if r.engine_id == "moa:mix")
check("registered with adapter moa", row.adapter == "moa")
check("context is the narrowest member", row.context_window == 4096,
      str(row.context_window))
check("usable mixture enabled", row.status == "enabled")
store.set_status("agg", "disabled")
asyncio.run(routing_seed.sync(store, FakeSeedEngine()))
row = next(r for r in store.engines() if r.engine_id == "moa:mix")
check("dead aggregator disables the mixture", row.status == "disabled")

print("\nthe default config wires itself once")
real_claude, real_kimi = claude_code.available, kimimod.available
claude_code.available = lambda: True
kimimod.available = lambda: False
try:
    fresh = RoutingStore(tmp / "fresh.db")

    class FakeInfo:
        max_context = 8192
        capabilities = set()

    class LocalSeedEngine:
        async def available(self):
            return True

        async def installed_models(self):
            return ["loc-a", "loc-b"]

        async def info(self, name):
            return FakeInfo()

    asyncio.run(routing_seed.sync(fresh, LocalSeedEngine()))
    default = fresh.moa_config("default")
    check("default mixture created", default is not None)
    check("local models propose",
          default and "loc-a" in default["reference_models"])
    check("mid-tier hosted model aggregates",
          default and default["aggregator"] == "claude:sonnet")
    check("in the fleet", any(r.engine_id == "moa:default"
                              for r in fresh.engines()))
    asyncio.run(routing_seed.sync(fresh, LocalSeedEngine()))
    check("not recreated or duplicated", len(fresh.moa_configs()) == 1)
    fresh.close()
finally:
    claude_code.available, kimimod.available = real_claude, real_kimi

print("\nforge moa shows the mixtures and their calls")
import contextlib                                                  # noqa: E402
import io                                                          # noqa: E402

from forge.cli import main as forge_main                           # noqa: E402


def cli(argv):
    """The CLI in-process. argparse exits on an unknown command, and that
    must fail the case rather than end the script."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            code = forge_main(argv)
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    return code, out.getvalue()


code, out = cli(["moa", "list", "--db", str(DB)])
check("cli lists the mixture", code == 0 and "moa:mix" in out, out[:80])
code, out = cli(["moa", "calls", "--db", str(DB)])
check("cli shows the call breakdown", code == 0 and "moa:mix" in out
      and "aggregator" in out and "reference" in out, out[:120])

store.close()
print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
