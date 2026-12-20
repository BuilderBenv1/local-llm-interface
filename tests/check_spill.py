"""Tool-result spillover: oversized results are stored, never thrown away.

What is pinned here, and why it matters:
  * a result at or under the threshold enters context WHOLE - the old fixed
    6k truncation no longer applies on the loop paths
  * over the threshold, the full text lands in the state database and the
    stub carries id, size, head and tail - and teaches the fetch call
  * fetch_stored_result pages through the stored text and says plainly when
    the end is reached, or when the id or offset is wrong
  * the threshold is data (state_config), not a constant
  * end to end: an agent loop that hits a spill can immediately call the
    unadvertised fetch tool and finish
"""
import asyncio
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forge.state as state                                        # noqa: E402

tmp = Path(tempfile.mkdtemp())
state.DB_PATH = tmp / "state.db"

from forge import spill                                            # noqa: E402
from forge.harness.agent import run_agent                          # noqa: E402
from forge.tools.base import ToolContext, ToolResult, ToolSpec     # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


ctx = ToolContext(workspace=tmp, run_id="run-9")
BIG = "HEADSTART " + ("x" * 30_000) + " TAILEND"

print("under the threshold, results pass through whole")
mid = ToolResult(True, output="y" * 10_000)
rendered = spill.render(mid, "some_tool", ctx)
check("10k chars kept intact", rendered == "y" * 10_000,
      f"len {len(rendered)}")

print("\nover the threshold, stored and stubbed")
big = ToolResult(True, output=BIG)
stub = spill.render(big, "big_tool", ctx)
match = re.search(r"stored in full as result ([0-9a-f]{32})", stub)
check("stub names the stored id", match is not None)
rid = match.group(1) if match else ""
check("stub carries the size", f"{len(BIG):,}" in stub)
check("stub keeps the head", "HEADSTART" in stub)
check("stub keeps the tail", "TAILEND" in stub)
check("stub teaches the fetch call", "name: fetch_stored_result" in stub)
store = spill.SpillStore()
row = store.fetch(rid)
check("full text persisted", row is not None and row["content"] == BIG)
check("provenance recorded", row["run_id"] == "run-9"
      and row["tool"] == "big_tool")

print("\npaging through the stored result")
fetcher = spill.FetchStoredResult()
first = asyncio.run(fetcher.run({"id": rid}, ctx))
check("first page ok", first.ok and "HEADSTART" in first.output)
check("continuation offset offered", "continue with offset: 4000"
      in first.output)
last = asyncio.run(fetcher.run({"id": rid, "offset": len(BIG) - 500}, ctx))
check("last page reaches the end", last.ok and "TAILEND" in last.output
      and "[end of stored result]" in last.output)

print("\nfailures are plain and actionable")
missing = asyncio.run(fetcher.run({"id": "f" * 32}, ctx))
check("unknown id refused", not missing.ok and "No stored result" in missing.error)
past = asyncio.run(fetcher.run({"id": rid, "offset": 10 ** 7}, ctx))
check("offset past the end refused", not past.ok
      and "past the end" in past.error)

print("\nthe threshold is data")
db = state.connect()
db.execute("UPDATE state_config SET value = 3000 WHERE name = 'spill_threshold'")
db.commit()
db.close()
small_spill = spill.render(ToolResult(True, output="z" * 5_000), "t", ctx)
check("5k spills once the knob says 3k", "stored in full" in small_spill)
store.close()

print("\nend to end: spill, fetch, answer")


class FakeCompletion:
    def __init__(self, text):
        self.text = text
        self.prompt_tokens = 10
        self.output_tokens = 5
        self.truncated = False
        self.context_wall = False


class FakeEngine:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    async def chat(self, model, messages, **kw):
        self.seen.append([dict(m) for m in messages])
        r = self.replies.pop(0)
        return FakeCompletion(r(messages) if callable(r) else r)


class BigTool:
    spec = ToolSpec(name="big_tool", description="Returns a lot.",
                    parameters={"type": "object", "properties": {},
                                "required": []})

    async def run(self, args, ctx):
        return ToolResult(True, output=BIG)


def fetch_reply(messages):
    m = re.search(r"stored in full as result ([0-9a-f]{32})",
                  messages[-1]["content"])
    return (f"```tool\nname: fetch_stored_result\nid: {m.group(1)}\n```"
            if m else "no stub found")


engine = FakeEngine([
    "```tool\nname: big_tool\n```",
    fetch_reply,
    "All done.",
])
result = asyncio.run(run_agent(
    engine, "fake-model", "You test things.", "Get the data.",
    [BigTool()], ctx, max_tool_calls=4))
check("loop finished with the answer", result.text == "All done.")
check("both calls counted", result.tool_calls == 2)
spilled_msg = engine.seen[1][-1]["content"]
check("loop context got the stub, not 30k chars",
      "stored in full" in spilled_msg and len(spilled_msg) < 6000,
      f"len {len(spilled_msg)}")
fetched_msg = engine.seen[2][-1]["content"]
check("unadvertised fetch tool worked in the loop",
      "chars 0-4,000" in fetched_msg)

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
