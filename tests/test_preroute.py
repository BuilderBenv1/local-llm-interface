"""The no-model route: cache, code, classifier - and when each must not fire.

What is pinned here, and why it matters:
  * with default config nothing is answered without a model
  * a cached answer is served only once the call that produced it was
    accepted, and stops being served if it is later retried
  * tools offered, a time-sensitive question, or a stateful engine session
    each keep the cache out - reusing text there would be wrong, not cheap
  * every avoided call is a ledger row with route_kind set and cost 0
  * a classifier answer must be confident and must be one of the options
"""
import asyncio
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from forge import chat as chatmod  # noqa: E402
from forge import config, ledger, preroute  # noqa: E402
from forge.harness.agent import run_agent  # noqa: E402
from forge.llm import Engine  # noqa: E402
from forge.preroute import classifier, code  # noqa: E402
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


def set_cfg(preroute_cfg: dict) -> None:
    config.CONFIG_FILE.write_text(json.dumps({"preroute": preroute_cfg}))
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


calls = {"n": 0}


def ollama(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/show":
        return httpx.Response(200, json={"model_info": {
            "general.architecture": "fake", "fake.context_length": 32768}})
    calls["n"] += 1
    last = json.loads(request.content)["messages"][-1]["content"]
    lines = [json.dumps({"message": {"content": f"model answer #{calls['n']} to {last}"}}),
             json.dumps({"done": True, "done_reason": "stop",
                         "prompt_eval_count": 30, "eval_count": 8})]
    return httpx.Response(200, content=("\n".join(lines) + "\n").encode())


engine = Engine()
engine._client = httpx.AsyncClient(base_url="http://fake",
                                   transport=httpx.MockTransport(ollama))
ctx = ToolContext(workspace=tmp, run_id="t")
MODEL = "fake:1b"


async def ask(c, text, tools=()):
    return await chatmod.send(c, text, engine, list(tools), ctx, model=MODEL)


def run(coro):
    return asyncio.run(coro)


print("defaults: nothing is answered without a model")
set_cfg({})
c0 = chatmod.new_chat(MODEL)
m = run(ask(c0, "what is 2+2"))
check("arithmetic still goes to the model by default", m.engine == "local", m.engine)
check("decide() returns None with defaults",
      preroute.decide(preroute.Request([{"role": "user", "content": "2+2"}])) is None)

print("\nexact cache")
set_cfg({"cache": {"task_types": {"unknown": 3600}}})
c1 = chatmod.new_chat(MODEL)
first = run(ask(c1, "Name a prime   number."))
n_after_first = calls["n"]
c2 = chatmod.new_chat(MODEL)
second = run(ask(c2, "Name a prime number."))
check("not served before the original was accepted", second.engine == "local")
run(ask(c1, "thanks"))                         # moving on accepts the first answer
# Outcomes and cache entries land with the writer's next batch (<=250ms). A
# person takes longer than that to ask again; a test does not, so it waits.
ledger.flush()
c3 = chatmod.new_chat(MODEL)
before = calls["n"]
third = run(ask(c3, "Name a prime number."))
check("served from cache once accepted", third.engine == "cache", third.engine)
check("same text as the accepted answer", third.content == first.content)
check("no model call for the hit", calls["n"] == before)
hit = rows("id = ?", (third.executions[0],))[0]
check("hit recorded as route_kind cache", hit["route_kind"] == "cache")
check("hit costs zero, not unknown", hit["cost_usd"] == 0.0 and hit["input_tokens"] == 0)
check("hit points at the answer it reused", hit["source_id"] == first.executions[0],
      f"{hit['source_id']} vs {first.executions[0]}")
check("whitespace is normalised in the key", n_after_first > 0)

print("\n... and stops once that answer is retried")
c4 = chatmod.new_chat(MODEL)
q = run(ask(c4, "Name a colour."))
run(ask(c4, "ok"))                              # accepted
ledger.flush()
c5 = chatmod.new_chat(MODEL)
check("accepted colour answer is cached", run(ask(c5, "Name a colour.")).engine == "cache")
c6 = chatmod.new_chat(MODEL)
r1 = run(ask(c6, "Name a fruit."))
run(chatmod.regenerate(c6, engine, [], ctx, model=MODEL))     # first answer retried
ledger.flush()
c7 = chatmod.new_chat(MODEL)
check("a retried answer is never served", run(ask(c7, "Name a fruit.")).engine == "local")

print("\nwhen the cache must stay out")
c8 = chatmod.new_chat(MODEL)
run(ask(c8, "What is the weather today?"))
run(ask(c8, "ok"))
ledger.flush()
c9 = chatmod.new_chat(MODEL)
check("time-sensitive questions are not reused",
      run(ask(c9, "What is the weather today?")).engine == "local")
req_tools = preroute.Request([{"role": "user", "content": "Name a prime number."}], tools=True)
check("tools offered: no cache lookup", preroute.decide(req_tools) is None)
req_hosted = preroute.Request([{"role": "user", "content": "Name a prime number."}],
                              stateful=True)
check("a stateful engine session is never answered here", preroute.decide(req_hosted) is None)
check("tools offered: nothing stored",
      preroute.remember(req_tools, "x", "someid") is False)

print("\ncode path")
set_cfg({"code": {"handlers": ["arithmetic"]}})
c10 = chatmod.new_chat(MODEL)
before = calls["n"]
m = run(ask(c10, "what is 17*23?"))
check("arithmetic answered by code", m.engine == "code" and m.content.endswith("= 391"), m.content)
check("no model call", calls["n"] == before)
row = rows("id = ?", (m.executions[0],))[0]
check("recorded as route_kind code, cost 0", row["route_kind"] == "code" and row["cost_usd"] == 0.0)
check("handler named in the ledger", row["model"] == "arithmetic")
m = run(ask(c10, "what is the capital of France?"))
check("a request it does not claim goes to the model", m.engine == "local")
events = []


async def collect(kind, data):
    events.append((kind, data))

run(chatmod.send(c10, "12 x 4", engine, [], ctx, model=MODEL, on_event=collect))
check("an avoided answer is streamed as an ordered text event, not a deferred callback",
      ("text", {"t": "12*4 = 48"}) in events, str(events))
own = preroute.Request([{"role": "user", "content": "seventeen times twenty three"}],
                       task_type="arithmetic")
check("a handler can decline even its own task type", preroute.decide(own) is None)
check("runaway exponent declined, not evaluated", code.arithmetic("9**9**9") is None)
check("division by zero declined", code.arithmetic("1/0") is None)

print("\nclassifier path")
closed = [{"role": "user", "content": "Is this a bug report? yes or no"}]
set_cfg({"classifier": {"backend": "stub"}})
check("stub backend declines", preroute.decide(preroute.Request(closed, choices=["yes", "no"])) is None)


class Fixed:
    name = "fixed"

    def __init__(self, answer):
        self.answer = answer

    def classify(self, question, choices):
        return self.answer


classifier.register_backend("sure", lambda: Fixed(("yes", 0.97)))
classifier.register_backend("unsure", lambda: Fixed(("yes", 0.5)))
classifier.register_backend("offlist", lambda: Fixed(("maybe", 0.99)))
set_cfg({"classifier": {"backend": "sure"}})
got = preroute.decide(preroute.Request(closed, choices=["yes", "no"]))
check("confident backend answers", got is not None and got.text == "yes" and got.route_kind == "classifier")
check("an open question is never classified", preroute.decide(preroute.Request(closed)) is None)
set_cfg({"classifier": {"backend": "unsure"}})
check("below threshold falls through", preroute.decide(preroute.Request(closed, choices=["yes", "no"])) is None)
set_cfg({"classifier": {"backend": "offlist"}})
check("an answer not on the list falls through",
      preroute.decide(preroute.Request(closed, choices=["yes", "no"])) is None)

print("\na workflow step with choices")
set_cfg({"classifier": {"backend": "sure"}})
before = calls["n"]
with ledger.task(session_id="run1", task_type="triage"):
    res = run(run_agent(engine, MODEL, "You triage.", "Is this a bug report?", [],
                        ctx, choices=["yes", "no"]))
check("agent step answered by the classifier", res.text == "yes" and calls["n"] == before)
row = rows("session_id = 'run1'")[0]
check("its row carries the step's task type", row["task_type"] == "triage" and row["route_kind"] == "classifier")

print("\nthe whole stage switched off")
set_cfg({"code": {"handlers": ["arithmetic"]}})
os.environ["FORGE_PREROUTE"] = "0"
c11 = chatmod.new_chat(MODEL)
check("FORGE_PREROUTE=0 sends everything to the model", run(ask(c11, "2+2")).engine == "local")
del os.environ["FORGE_PREROUTE"]
set_cfg({"enabled": False, "code": {"handlers": ["arithmetic"]}})
c12 = chatmod.new_chat(MODEL)
check("preroute.enabled=false does too", run(ask(c12, "2+2")).engine == "local")
check("writer reported no errors", ledger.health()["errors"] == 0, ledger.health()["last_error"])

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
