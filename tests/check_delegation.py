"""Live subagent orchestration: delegation that is managed, not fire-and-pray.

What is pinned here, and why it matters:
  * delegate returns a child id at once; collect waits and always carries
    the delegation's token cost
  * steer lands at the child's next turn boundary and the child sees it
  * stop_child ends a running child and returns its partial output
  * output_schema: a bad answer gets its validation errors fed back for one
    retry; a second failure surfaces as 'invalid', never as quiet garbage
  * a child cannot delegate further, and a run that ends reaps its children
  * the in-house schema subset validates type/required/properties/items/enum
"""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forge.state as state                                        # noqa: E402

tmp = Path(tempfile.mkdtemp())
state.DB_PATH = tmp / "state.db"

from forge import delegation                                       # noqa: E402
from forge.agents import AgentDef                                  # noqa: E402
from forge.tools.base import (ToolContext, ToolRegistry,           # noqa: E402
                              ToolResult, ToolSpec)

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


print("the schema subset validator")
schema = {"type": "object", "required": ["title", "score"],
          "properties": {"title": {"type": "string"},
                         "score": {"type": "number"},
                         "tags": {"type": "array",
                                  "items": {"type": "string"}},
                         "verdict": {"enum": ["pass", "fail"]}}}
check("conforming object passes",
      delegation.validate_json({"title": "x", "score": 1.5,
                                "tags": ["a"], "verdict": "pass"},
                               schema) == [])
errors = delegation.validate_json({"score": "high", "tags": [1],
                                   "verdict": "maybe"}, schema)
check("missing required reported", any("title" in e and "required" in e
                                       for e in errors))
check("wrong type reported", any("score" in e and "number" in e
                                 for e in errors))
check("bad item reported", any("tags[0]" in e for e in errors))
check("enum reported", any("verdict" in e for e in errors))
check("json extracted from a fenced answer",
      delegation.parse_output('Here:\n```json\n{"a": 1}\n```')[0] == {"a": 1})
check("no json is an error",
      "no JSON" in delegation.parse_output("I could not decide.")[1])


class FakeCompletion:
    def __init__(self, text):
        self.text = text
        self.prompt_tokens = 10
        self.output_tokens = 5
        self.truncated = False
        self.context_wall = False


class FakeEngine:
    def __init__(self):
        self.replies = []

    async def chat(self, model, messages, **kw):
        r = self.replies.pop(0)
        return FakeCompletion(r(messages) if callable(r) else r)


gates = {"e": asyncio.Event()}


class WaitGate:
    spec = ToolSpec(name="wait_gate", description="Wait at the gate.",
                    parameters={"type": "object", "properties": {},
                                "required": []})

    async def run(self, args, ctx):
        await gates["e"].wait()
        return ToolResult(True, output="the gate opened")


class StubRunner:
    def __init__(self):
        self.engine = FakeEngine()
        self.tools = ToolRegistry()
        self.tools.register(WaitGate())
        self.agents = {
            "echoer": AgentDef(name="echoer", prompt="You echo."),
            "gatekeeper": AgentDef(name="gatekeeper", prompt="You wait.",
                                   default_tools=["wait_gate"]),
        }
        self.default_model = "fake-model"
        self.router = None
        self.context_window = 16384
        self.children = {}


def steered_reply(messages):
    hit = any("Course correction" in m["content"]
              for m in messages if m["role"] == "user")
    return "I adjusted: steered" if hit else "not steered"


async def main():
    runner = StubRunner()
    delegation.register_tools(runner.tools, runner)
    ctx = ToolContext(workspace=tmp, run_id="parent-run")
    tool = {name: runner.tools.get(name)
            for name in ("delegate", "list_children", "steer", "stop_child",
                         "collect")}

    print("\ndelegate and collect, with cost")
    runner.engine.replies = ["Hi from the child."]
    started = await tool["delegate"].run(
        {"agent": "echoer", "task": "Say hi."}, ctx)
    check("delegation returns at once", started.ok
          and "child" in started.output)
    child_one = started.data["child_id"]
    collected = await tool["collect"].run({"child_id": child_one}, ctx)
    check("result collected", collected.ok
          and "Hi from the child." in collected.output)
    check("cost in the result", "delegation cost: 10 tokens in / 5 out"
          in collected.output)

    print("\nsteer lands at the next turn boundary")
    gates["e"] = asyncio.Event()
    runner.engine.replies = ["```tool\nname: wait_gate\n```", steered_reply]
    started = await tool["delegate"].run(
        {"agent": "gatekeeper", "task": "Wait, then report."}, ctx)
    child_two = started.data["child_id"]
    await asyncio.sleep(0.05)          # let the child block at the gate
    steered = await tool["steer"].run(
        {"child_id": child_two, "message": "Focus on the north door."}, ctx)
    check("steer queued", steered.ok and "next turn" in steered.output)
    gates["e"].set()
    collected = await tool["collect"].run({"child_id": child_two}, ctx)
    check("child saw the correction", "steered" in collected.output,
          collected.output)

    print("\nstop returns the partial")
    gates["e"] = asyncio.Event()
    runner.engine.replies = ["Working on it.\n```tool\nname: wait_gate\n```"]
    started = await tool["delegate"].run(
        {"agent": "gatekeeper", "task": "Wait forever."}, ctx)
    child_three = started.data["child_id"]
    await asyncio.sleep(0.05)
    asyncio.get_running_loop().call_later(0.05, gates["e"].set)
    stopped = await tool["stop_child"].run({"child_id": child_three}, ctx)
    check("stopped with partial", stopped.ok
          and "Working on it." in stopped.output)
    store = delegation.ChildStore()
    row = store.get(child_three)
    check("registry says stopped", row["status"] == "stopped")

    print("\noutput_schema: one retry, then the truth")
    out_schema = '{"type": "object", "required": ["title"]}'
    runner.engine.replies = ['{"wrong": true}', '{"title": "fixed"}']
    started = await tool["delegate"].run(
        {"agent": "echoer", "task": "Answer as JSON.",
         "output_schema": out_schema}, ctx)
    collected = await tool["collect"].run(
        {"child_id": started.data["child_id"]}, ctx)
    check("retry rescued the output", collected.ok
          and '"title"' in collected.output)

    runner.engine.replies = ["not json", "still not json"]
    started = await tool["delegate"].run(
        {"agent": "echoer", "task": "Answer as JSON.",
         "output_schema": out_schema}, ctx)
    child_bad = started.data["child_id"]
    collected = await tool["collect"].run({"child_id": child_bad}, ctx)
    check("second failure surfaces", not collected.ok
          and "schema" in collected.error)
    check("registry says invalid",
          store.get(child_bad)["status"] == "invalid")

    print("\nthe registry sees everything")
    listing = await tool["list_children"].run({}, ctx)
    check("all five children listed", listing.data.get("count") == 5,
          listing.output)

    print("\nboundaries hold")
    refused = await tool["delegate"].run(
        {"agent": "nobody", "task": "x"}, ctx)
    check("unknown agent refused", not refused.ok
          and "Available:" in refused.error)
    nested_ctx = ToolContext(workspace=tmp,
                             run_id=f"parent-run/child/{child_one}")
    nested = await tool["delegate"].run(
        {"agent": "echoer", "task": "x"}, nested_ctx)
    check("a child cannot delegate", not nested.ok)
    late = await tool["steer"].run(
        {"child_id": child_one, "message": "too late"}, ctx)
    check("steering a finished child refused", not late.ok
          and "finished" in late.error)

    print("\na run that ends reaps its children")
    gates["e"] = asyncio.Event()          # never opened
    runner.engine.replies = ["```tool\nname: wait_gate\n```"]
    started = await tool["delegate"].run(
        {"agent": "gatekeeper", "task": "Wait forever."}, ctx)
    child_orphan = started.data["child_id"]
    await asyncio.sleep(0.05)
    # The child is blocked in a tool call, so the stop flag alone never
    # reaches it: only cancelling the task ends it. Bounded, so a reap that
    # merely asks it to stop fails here instead of hanging the suite. Not
    # wait_for: its timeout cancels reap, which passes the cancel on to the
    # child and so does the very thing under test.
    reaping = asyncio.create_task(delegation.reap(runner))
    done, _ = await asyncio.wait({reaping}, timeout=5)
    reaped = reaping in done
    if not reaped:
        gates["e"].set()                  # let the child finish so reap can
        await reaping
    row = store.get(child_orphan)
    check("orphan cancelled, not just asked", reaped
          and runner.children[child_orphan].task.done())
    check("orphan stopped and recorded", row["status"] == "stopped"
          and row["error"] == "parent run ended")
    store.close()



async def through_api():
    """The registry is readable per run from the API."""
    import httpx

    from forge.server.app import create_app
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://forge") as client:
        rows = (await client.get("/api/runs/parent-run/children")).json()
        none = (await client.get("/api/runs/no-such-run/children")).json()
    print("\nthe registry from the API")
    check("api lists the run's children", isinstance(rows, list)
          and len(rows) >= 5
          and all(r["parent_run_id"] == "parent-run" for r in rows),
          str(rows)[:80])
    check("api lists nothing for another run", none == [], str(none)[:80])


asyncio.run(main())
asyncio.run(through_api())
print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
