"""The execution ledger, against a real (temporary) SQLite file.

What is pinned here, and why it matters:
  * the ledger shares the routing database and its migrations run once
  * a task's first call is the root and every later call hangs off it, so
    cost per task can be summed without guessing
  * outcomes only move from 'unknown': a failure is never overwritten by a
    later 'accepted', and the first verdict on a turn is the one that counts
  * moving on in chat marks the last turn accepted; regenerate marks retried
  * a failed Ollama call is still recorded - failures cost time and money
  * recording costs microseconds on the call path, not a database write
"""
import asyncio
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from forge import chat as chatmod  # noqa: E402
from forge import ledger  # noqa: E402
from forge.ledger import db as ledger_db  # noqa: E402
from forge.llm import Engine, OllamaError  # noqa: E402
from forge.routing import RoutingStore  # noqa: E402
from forge.tools.base import ToolContext  # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


tmpdir = Path(tempfile.mkdtemp())
DB = tmpdir / "routing.db"
chatmod.CHATS = tmpdir / "chats"


def rows(where: str = "1=1", args: tuple = ()) -> list[dict]:
    ledger.flush()
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in db.execute(
            f"SELECT * FROM executions WHERE {where} ORDER BY created_at", args)]
    finally:
        db.close()


# A fake Ollama: answers /api/show, and streams a reply whose text says what
# it was asked, so a test can tell turns apart. "boom" in the last message
# makes it fail the way Ollama does.
def ollama(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/show":
        return httpx.Response(200, json={"model_info": {
            "general.architecture": "fake", "fake.context_length": 32768},
            "capabilities": ["completion"]})
    body = json.loads(request.content)
    last = body["messages"][-1]["content"]
    if "boom" in last:
        return httpx.Response(500, json={"error": "model exploded"})
    words = f"you said {last[-20:]}".split(" ")
    lines = [json.dumps({"message": {"content": w + " "}}) for w in words]
    lines.append(json.dumps({"done": True, "done_reason": "stop",
                             "prompt_eval_count": 40, "eval_count": len(words)}))
    return httpx.Response(200, content=("\n".join(lines) + "\n").encode())


def fake_engine() -> Engine:
    e = Engine()
    e._client = httpx.AsyncClient(base_url="http://fake",
                                  transport=httpx.MockTransport(ollama))
    return e


print("shares the routing database, migrations run once")
RoutingStore(DB).close()
ledger.configure(path=DB, enabled=True)
db = ledger_db.connect(DB)
first = ledger_db.migrate(db)
again = ledger_db.migrate(db)
tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
db.close()
check("001 applied", "001_executions" in first, str(first))
check("second run applies nothing", again == [], str(again))
check("routing tables still there", "routing_decisions" in tables)
check("executions in the same file", "executions" in tables)

print("\ntask scope: root, children, nesting")
with ledger.task(session_id="s1", task_type="coding", tier="high") as outer:
    a = ledger.Call(engine="ollama", model="m").close(input_tokens=1, output_tokens=1, cost_usd=0.0)
    b = ledger.Call(engine="ollama", model="m").close(input_tokens=1, output_tokens=1, cost_usd=0.0)
    with ledger.task(task_type="summarisation") as inner:
        c = ledger.Call(engine="ollama", model="m").close()
        d = ledger.Call(engine="ollama", model="m").close()
by = {r["id"]: r for r in rows("session_id = 's1'")}
check("first call is the root", by[a]["parent_id"] is None)
check("second call hangs off the root", by[b]["parent_id"] == a)
check("nested task's root is a child of the outer root", by[c]["parent_id"] == a)
check("nested task's later call hangs off its own root", by[d]["parent_id"] == c)
check("scope fields recorded", by[a]["task_type"] == "coding" and by[a]["tier"] == "high")
check("nested task_type overrides", by[c]["task_type"] == "summarisation")
check("outer task collected its own calls", outer.ids == [a, b], str(outer.ids))
check("inner task collected its own calls", inner.ids == [c, d])
check("outside any task, no parent and type unknown",
      by.get(a) and ledger.current().task is None and ledger.current().task_type == "unknown")

print("\noutcomes only move from unknown")
with ledger.task(session_id="s2"):
    ok_id = ledger.Call(engine="ollama", model="m").close()
    bad_id = ledger.Call(engine="ollama", model="m").close(error="timeout")
ledger.mark([ok_id, bad_id], "accepted")
ledger.mark([ok_id], "retried")
by = {r["id"]: r for r in rows("session_id = 's2'")}
check("an error closes as failed", by[bad_id]["outcome"] == "failed")
check("failed is not overwritten by accepted", by[bad_id]["outcome"] == "failed")
check("first verdict sticks", by[ok_id]["outcome"] == "accepted", by[ok_id]["outcome"])
check("outcome_at stamped", bool(by[ok_id]["outcome_at"]))
try:
    ledger.mark(ok_id, "great")
    check("invented outcome refused", False)
except ValueError:
    check("invented outcome refused", True)

print("\nOllama calls, success and failure")
engine = fake_engine()


async def ollama_calls():
    with ledger.task(session_id="s3"):
        out = await engine.chat("fake:1b", [{"role": "user", "content": "hello"}])
    try:
        with ledger.task(session_id="s3"):
            await engine.chat("fake:1b", [{"role": "user", "content": "boom"}])
        return out, False
    except OllamaError:
        return out, True

out, raised = asyncio.run(ollama_calls())
got = rows("session_id = 's3'")
check("success recorded with tokens", got[0]["input_tokens"] == 40 and got[0]["output_tokens"] > 0)
check("local cost is a real zero", got[0]["cost_usd"] == 0.0)
check("time to first token and total measured",
      got[0]["ttft_ms"] is not None and got[0]["total_ms"] >= got[0]["ttft_ms"])
check("engine and model recorded", got[0]["engine"] == "ollama" and got[0]["model"] == "fake:1b")
check("the error still raised to the caller", raised)
check("the failed call is in the ledger", len(got) == 2 and got[1]["outcome"] == "failed",
      str([(g["outcome"], g["error"]) for g in got]))

print("\nchat: moving on is accepted, regenerate is retried")
c = chatmod.new_chat(model="fake:1b")
ctx = ToolContext(workspace=tmpdir, run_id=c.id)


async def conversation():
    m1 = await chatmod.send(c, "first question", engine, [], ctx, model="fake:1b")
    m2 = await chatmod.send(c, "second question", engine, [], ctx, model="fake:1b")
    m3 = await chatmod.regenerate(c, engine, [], ctx, model="fake:1b")
    return m1, m2, m3

m1, m2, m3 = asyncio.run(conversation())
by = {r["id"]: r for r in rows("session_id = ?", (c.id,))}
check("each message knows its executions", m1.executions and m2.executions and m3.executions)
check("turn 1 accepted when the user moved on", by[m1.executions[0]]["outcome"] == "accepted")
check("turn 2 retried by regenerate", by[m2.executions[0]]["outcome"] == "retried")
check("the regenerated answer is still open", by[m3.executions[0]]["outcome"] == "unknown")
check("regenerate asked the same question", "second question" in m3.content, m3.content)
check("the replaced answer left the transcript",
      [m.role for m in c.messages] == ["user", "assistant", "user", "assistant"])
check("chat turns carry a prompt version and strategy",
      by[m1.executions[0]]["prompt_version"] and by[m1.executions[0]]["context_strategy"] == "full")
reloaded = chatmod.load(c.id)
check("executions survive a save and load", reloaded.messages[-1].executions == m3.executions)

print("\nthe call path pays for a queue put, not a write")
N = 2000
t0 = time.perf_counter()
for _ in range(N):
    ledger.Call(engine="ollama", model="m").close(input_tokens=1, output_tokens=1, cost_usd=0.0)
per_call_us = (time.perf_counter() - t0) / N * 1e6
check(f"open+close under 100us per call (measured {per_call_us:.1f}us)", per_call_us < 100)
ledger.flush(10)

print("\nswitched off, nothing is written")
ledger.configure(path=DB, enabled=False)
before = len(rows())
ledger.Call(engine="ollama", model="m").close()
ledger.configure(path=DB, enabled=True)
check("disabled ledger writes nothing", len(rows()) == before)
check("writer reported no errors", ledger.health()["errors"] == 0, ledger.health()["last_error"])

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
