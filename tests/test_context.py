"""Context strategy and prompt version as routing choices; Claude cache tokens.

What is pinned here, and why it matters:
  * with nothing configured every task is `full` - default behaviour is the
    behaviour from before this existed, byte for byte in what is sent
  * trimmed sends only the last few turns and leaves the transcript alone
  * summary folds older turns into notes eagerly, and the summarising call is
    a child of the turn in the ledger, so its cost lands on that task
  * the router's decision now carries the context plan and prompt version
  * Claude's cache read/write tokens reach the ledger, through the real CLI
    code path, because input_tokens alone excludes them
"""
import asyncio
import json
import os
import sqlite3
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from forge import chat as chatmod  # noqa: E402
from forge import claude_code, config, ledger  # noqa: E402
from forge.harness.agent import _visible  # noqa: E402
from forge.routing import Router, RoutingStore, TaskSpec  # noqa: E402
from forge.routing.context import ContextPlan, plan  # noqa: E402
from forge.tools.base import ToolContext  # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


tmp = Path(tempfile.mkdtemp())
DB = tmp / "routing.db"
chatmod.CHATS = tmp / "chats"
config.CONFIG_FILE = tmp / "config.json"
ledger.configure(path=DB, enabled=True)


def set_cfg(cfg: dict) -> None:
    config.CONFIG_FILE.write_text(json.dumps(cfg))
    config._cache.clear()


def rows(where="1=1", args=()):
    ledger.flush()
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in db.execute(
            f"SELECT * FROM executions WHERE {where} ORDER BY created_at", args)]
    finally:
        db.close()


sent: list[list[dict]] = []


def ollama(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/show":
        return httpx.Response(200, json={"model_info": {
            "general.architecture": "fake", "fake.context_length": 32768}})
    msgs = json.loads(request.content)["messages"]
    sent.append(msgs)
    is_summary = msgs[0]["content"].startswith("Summarise")
    text = "NOTES: earlier turns" if is_summary else f"reply to {msgs[-1]['content']}"
    lines = [json.dumps({"message": {"content": text}}),
             json.dumps({"done": True, "done_reason": "stop",
                         "prompt_eval_count": 10, "eval_count": 3})]
    return httpx.Response(200, content=("\n".join(lines) + "\n").encode())


from forge.llm import Engine  # noqa: E402

engine = Engine()
engine._client = httpx.AsyncClient(base_url="http://fake",
                                   transport=httpx.MockTransport(ollama))
ctx = ToolContext(workspace=tmp, run_id="t")
MODEL = "fake:1b"


def converse(c, n):
    async def go():
        out = []
        for i in range(n):
            out.append(await chatmod.send(c, f"question {i}", engine, [], ctx, model=MODEL))
        return out
    return asyncio.run(go())


print("plan(): defaults and fallbacks")
set_cfg({})
check("nothing configured is full", plan("unknown").strategy == "full")
check("hosted engines are engine_session", plan("unknown", "claude").strategy == "engine_session")
set_cfg({"context": {"task_types": {"unknown": {"strategy": "trimmed", "turns": 2},
                                    "coding": "summary", "odd": "everything"}}})
p = plan("unknown")
check("configured trimmed", p.strategy == "trimmed" and p.turns == 2)
check("shorthand string accepted", plan("coding").strategy == "summary")
p = plan("coding", supported=("full", "trimmed"))
check("unsupported here falls back to full, and says why", p.strategy == "full" and p.note, p.note)
check("an unknown strategy falls back to full", plan("odd").strategy == "full")
check("an unconfigured task type stays full", plan("writing").strategy == "full")

print("\nchat, full (default): every turn is sent")
set_cfg({})
c = chatmod.new_chat(MODEL)
sent.clear()
msgs = converse(c, 4)
check("last call carried the whole transcript", len(sent[-1]) == 1 + 7, str(len(sent[-1])))
check("recorded as full", rows("id = ?", (msgs[-1].executions[0],))[0]["context_strategy"] == "full")

print("\nchat, trimmed: system + the last turns, transcript untouched")
set_cfg({"context": {"task_types": {"unknown": {"strategy": "trimmed", "turns": 1}}}})
c = chatmod.new_chat(MODEL)
sent.clear()
msgs = converse(c, 4)
last = sent[-1]
check("system + one exchange + the question",
      [m["role"] for m in last] == ["system", "user", "assistant", "user"],
      str([m["role"] for m in last]))
check("the question sent is the latest", last[-1]["content"] == "question 3")
check("older turns are not sent", all("question 0" not in m["content"] for m in last))
check("the transcript keeps every turn", len(c.messages) == 8)
check("recorded as trimmed", rows("id = ?", (msgs[-1].executions[0],))[0]["context_strategy"] == "trimmed")

print("\nchat, summary: older turns folded into notes, cost on the turn")
set_cfg({"context": {"task_types": {"unknown": {"strategy": "summary", "turns": 1}}}})
c = chatmod.new_chat(MODEL)
sent.clear()
msgs = converse(c, 4)
check("a summary was made", c.summary.startswith("NOTES") and c.compactions >= 1,
      f"{c.summary!r} {c.compactions}")
check("the notes ride in the system prompt", "NOTES" in sent[-1][0]["content"])
check("only the recent turns stay verbatim", len(c.messages) <= 4, str(len(c.messages)))
turn_rows = [r for r in rows("session_id = ?", (c.id,)) if r["id"] in msgs[-1].executions]
check("the summarising call belongs to the turn's task", len(turn_rows) == 2, str(len(turn_rows)))
root = turn_rows[0]
check("as a child of the turn's root", turn_rows[1]["parent_id"] == root["id"])
check("recorded as summary", root["context_strategy"] == "summary")

print("\nthe router decides context and prompt version too")
store = RoutingStore(tmp / "routing-only.db")
store.upsert_engine("test:local", adapter="ollama", context_window=32768, cost_per_call=0.0)
router = Router(store)
set_cfg({"context": {"task_types": {"general": {"strategy": "trimmed", "turns": 3}}}})
d = router.route(TaskSpec(task_type="general", prompt_version="abc123"))
check("decision carries the context plan", d.context == ContextPlan("trimmed", 3))
check("decision carries the prompt version", d.prompt_version == "abc123")
set_cfg({"context": {"task_types": {"general": "summary"}}})
d = router.route(TaskSpec(task_type="general"))
check("a strategy the agent loop cannot run is not claimed", d.context.strategy == "full")
set_cfg({})
check("unconfigured decision is full", router.route(TaskSpec(task_type="general")).context.strategy == "full")

print("\nagent loop trimming")
loop = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
loop += [{"role": r, "content": str(i)} for i, r in enumerate(["assistant", "user"] * 5)]
check("full sends everything", _visible(loop, ContextPlan("full")) == loop)
v = _visible(loop, ContextPlan("trimmed", 1))
check("trimmed keeps system, task and the last exchange",
      [m["content"] for m in v] == ["s", "task", "8", "9"], str([m["content"] for m in v]))

print("\nClaude: cache tokens through the real CLI path")
bin_dir = tmp / "bin"
bin_dir.mkdir()
fake = bin_dir / "claude"
fake.write_text("#!" + sys.executable + "\n" + r'''
import json
for e in [
    {"type": "stream_event", "event": {"type": "content_block_delta",
        "delta": {"type": "text_delta", "text": "hi there"}}},
    {"type": "result", "session_id": "sess-1", "total_cost_usd": 0.0123,
     "usage": {"input_tokens": 12, "output_tokens": 7,
               "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 400}},
]:
    print(json.dumps(e), flush=True)
''')
fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
with ledger.task(session_id="claude-chat"):
    res = asyncio.run(claude_code.send("hello", model="claude:haiku"))
check("the fake CLI answered", res.text == "hi there", res.error)
r = rows("session_id = 'claude-chat'")[0]
check("cache read tokens recorded", r["cache_read_tokens"] == 9000)
check("cache write tokens recorded", r["cache_write_tokens"] == 400)
check("fresh input kept separate", r["input_tokens"] == 12 and r["output_tokens"] == 7)
check("the CLI's cost recorded", abs(r["cost_usd"] - 0.0123) < 1e-9)
check("strategy is the engine's session", r["context_strategy"] == "engine_session")
check("time to first token measured", r["ttft_ms"] is not None)

fake.write_text("#!" + sys.executable + "\nimport sys; sys.stderr.write('not signed in\\n'); sys.exit(1)\n")
with ledger.task(session_id="claude-dead"):
    res = asyncio.run(claude_code.send("hello", model="claude:haiku"))
r = rows("session_id = 'claude-dead'")[0]
check("no usage report: tokens and cost are unknown, not zero",
      r["input_tokens"] is None and r["cost_usd"] is None and r["cache_read_tokens"] is None)
check("and the call is failed", r["outcome"] == "failed" and "not signed in" in (r["error"] or ""))
check("writer reported no errors", ledger.health()["errors"] == 0, ledger.health()["last_error"])

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
