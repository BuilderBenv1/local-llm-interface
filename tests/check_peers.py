"""Peer messaging: persistence first, delivery when the handle next runs.

What is pinned here, and why it matters:
  * a sent message is a durable row BEFORE anyone sees it, and delivery
    only marks it - never moves or rewrites it
  * a handle's canonical thread holds its inbound messages and its replies,
    so one exchange is visible from both sides
  * end to end through the real runner: agent A messages agent B mid-run;
    B's node starts, gets the message injected, replies with reply_to; the
    reply is queued for A and both threads show the whole exchange
  * replying to a message that does not exist is refused; so is messaging
    your own handle, or a handle no agent answers to
  * two nodes for one handle starting together inject each message once
  * threads are readable from `forge peers` and the API
"""
import asyncio
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forge.state as state                                        # noqa: E402

tmp = Path(tempfile.mkdtemp())
state.DB_PATH = tmp / "state.db"

import re                                                          # noqa: E402

from forge import peers                                            # noqa: E402
from forge.harness.graph import load                               # noqa: E402
from forge.harness.runner import Runner                            # noqa: E402
from forge.tools.base import ToolContext                           # noqa: E402
from forge.tools.registry import build_registry                    # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


print("persistence first")
store = peers.PeerStore()
msg = store.send(from_agent="planner", to_agent="builder",
                 body="Use the small model.", run_id="r1")
row = store.thread("builder")[0]
check("row exists before any delivery", row["msg_id"] == msg
      and row["delivered_at"] is None)
check("sender's thread shows it too",
      store.thread("planner")[0]["msg_id"] == msg)
inbox = store.undelivered("builder")
check("waiting for the recipient", [m["msg_id"] for m in inbox] == [msg])
store.mark_delivered([msg])
check("delivery only marks",
      store.undelivered("builder") == []
      and store.thread("builder")[0]["body"] == "Use the small model.")

print("\nthe tool refuses nonsense")
ctx = ToolContext(workspace=tmp, run_id="r1", settings={"agent": "planner"})
tool = peers.PeerSend()
selfie = asyncio.run(tool.run({"to": "planner", "message": "hi me"}, ctx))
check("own handle refused", not selfie.ok and "your own handle" in selfie.error)
ghost = asyncio.run(tool.run({"to": "builder", "message": "re",
                              "reply_to": "nope"}, ctx))
check("reply to a ghost refused", not ghost.ok
      and "No message" in ghost.error)
typo = asyncio.run(tool.run({"to": "reviwer", "message": "hi"}, ctx))
check("unknown handle refused", not typo.ok
      and "'reviwer'" in typo.error and "reviewer" in typo.error
      and peers.PeerStore().thread("reviwer") == [], typo.error or typo.output)

print("\nend to end: a message crosses two agent nodes")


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


(tmp / "wf").mkdir()
(tmp / "wf" / "chatter.yaml").write_text("""\
name: Peer chatter
nodes:
  - id: plan
    kind: agent
    agent: planner
    tools: [peer_send]
    max_tool_calls: 2
    prompt: |
      Tell the reviewer what to check.
  - id: review
    kind: agent
    agent: reviewer
    needs: [plan]
    tools: [peer_send]
    max_tool_calls: 2
    prompt: |
      Handle your messages.
""", encoding="utf-8")


def reviewer_reply(messages):
    task = messages[1]["content"]
    m = re.search(r"\[([0-9a-f]{12})\] from planner: Check stand 4", task)
    if not m:
        return f"NO MESSAGE INJECTED: {task[:200]}"
    return (f"```tool\nname: peer_send\nto: planner\n"
            f"message: Stand 4 is fine\nreply_to: {m.group(1)}\n```")


engine = FakeEngine([
    "```tool\nname: peer_send\nto: reviewer\nmessage: Check stand 4\n```",
    "Told the reviewer.",
    reviewer_reply,
    "All handled.",
])
workspace = tmp / "run" / "workspace"
runner = Runner(load(tmp / "wf" / "chatter.yaml"), engine=engine,
                tools=build_registry(workspace), workspace=workspace,
                run_dir=tmp / "run", default_model="fake-model")
run_state = asyncio.run(runner.run())
check("run finished", run_state.status == "done", run_state.error)

reviewer_task = engine.seen[2][1]["content"]
check("message injected into the reviewer's node",
      "Messages from other agents" in reviewer_task
      and "Check stand 4" in reviewer_task)

thread_r = peers.PeerStore().thread("reviewer")
bodies = [(m["from_agent"], m["to_agent"], m["body"]) for m in thread_r]
check("reviewer's thread holds both sides",
      ("planner", "reviewer", "Check stand 4") in bodies
      and ("reviewer", "planner", "Stand 4 is fine") in bodies, str(bodies))
original = next(m for m in thread_r if m["body"] == "Check stand 4")
reply = next(m for m in thread_r if m["body"] == "Stand 4 is fine")
check("delivery recorded on injection", original["delivered_at"] is not None)
check("reply is threaded", reply["in_reply_to"] == original["msg_id"])
check("reply waits for the planner's next run",
      [m["msg_id"] for m in store.undelivered("planner")]
      == [reply["msg_id"]])
check("planner's thread shows the exchange",
      len(store.thread("planner")) >= 3)
handles = {h["agent"]: h for h in store.handles()}
check("handles listing counts the waiting reply",
      handles["planner"]["waiting"] == 1, str(handles.get("planner")))

print("\ntwo nodes for one handle start together")
# Both deliveries read the inbox before either claims it, the interleaving
# that let each inject the same messages. The barrier forces it every time.
ids = [store.send(from_agent="planner", to_agent="analyst", body=f"m{i}")
       for i in range(3)]
barrier = threading.Barrier(2, timeout=10)
real_undelivered = peers.PeerStore.undelivered


def undelivered_then_wait(self, to_agent):
    rows = real_undelivered(self, to_agent)
    barrier.wait()
    return rows


peers.PeerStore.undelivered = undelivered_then_wait
got = [None, None]


def node(i):
    got[i] = [m["msg_id"] for m in peers.deliver("analyst")]


threads = [threading.Thread(target=node, args=(i,)) for i in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
peers.PeerStore.undelivered = real_undelivered
injected = (got[0] or []) + (got[1] or [])
check("each message injected once", sorted(injected) == sorted(ids),
      f"first={got[0]} second={got[1]}")

print("\nthreads are readable from the CLI and the API")
import contextlib                                                  # noqa: E402
import io                                                          # noqa: E402

import httpx                                                       # noqa: E402

from forge.cli import main as forge_main                           # noqa: E402
from forge.server.app import create_app                            # noqa: E402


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


code, out = cli(["peers"])
check("cli lists handles", code == 0 and "reviewer" in out, out[:80])
code, out = cli(["peers", "reviewer"])
check("cli shows a thread", code == 0 and "Check stand 4" in out, out[:80])


async def through_api():
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://forge") as client:
        return ((await client.get("/api/peers")).json(),
                (await client.get("/api/peers/reviewer")).json())

api_handles, api_thread = asyncio.run(through_api())
check("api lists handles", isinstance(api_handles, list)
      and any(h["agent"] == "reviewer" for h in api_handles))
check("api shows a thread", isinstance(api_thread, list)
      and any(m["body"] == "Check stand 4" for m in api_thread))

store.close()

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
