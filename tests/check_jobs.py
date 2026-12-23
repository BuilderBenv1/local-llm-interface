"""Scheduled jobs: memory, continuity, notepad, and monitor mode.

What is pinned here, and why it matters:
  * schedules are data: due/claim advance deterministically, and claiming
    happens before running so a crash cannot cause a spin
  * two schedulers claiming the same due job at once: exactly one wins
  * {{memory}} and {{previous_output}} reach the agent's prompt, and the
    update_memory / append_notepad tools persist to the job row
  * monitor mode: an unchanged observation SKIPS the LLM entirely and logs
    a no-change run; a changed one runs and advances the stored hash -
    which only ever moves on a run that actually reported
  * bad schedules and bad memory JSON are refused with usable errors
  * jobs are reachable: `forge jobs` adds and lists them, tick runs what is
    due and records a job that cannot start, and the server's due-job loop
    starts with the app and is cancelled at shutdown
"""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forge.state as state                                        # noqa: E402

tmp = Path(tempfile.mkdtemp())
state.DB_PATH = tmp / "state.db"

from forge import jobs as jobsmod                                  # noqa: E402
from forge.tools.base import ToolResult, ToolSpec                  # noqa: E402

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
    def __init__(self, replies=()):
        self.replies = list(replies)
        self.calls = 0
        self.seen = []

    async def chat(self, model, messages, **kw):
        self.calls += 1
        self.seen.append([dict(m) for m in messages])
        return FakeCompletion(self.replies.pop(0))


class Observe:
    spec = ToolSpec(name="observe", description="Look at the thing.",
                    parameters={"type": "object", "properties": {},
                                "required": []})

    def __init__(self, feed):
        self.feed = feed

    async def run(self, args, ctx):
        return ToolResult(True, output=self.feed[0])


wf_dir = tmp / "workflows"
wf_dir.mkdir()
(wf_dir / "remember.yaml").write_text("""\
name: Remember things
nodes:
  - id: report
    kind: agent
    agent: writer
    tools: [update_memory, append_notepad]
    max_tool_calls: 3
    prompt: |
      Memory: {{memory}}
      Previous: {{previous_output}}
      Report.
""", encoding="utf-8")
(wf_dir / "watch.yaml").write_text("""\
name: Watch something
nodes:
  - id: look
    kind: tool
    tool: observe
  - id: assess
    kind: agent
    agent: summariser
    needs: [look]
    inputs: { seen: look.text }
    prompt: |
      Observed: {{seen}}
      Report.
""", encoding="utf-8")

store = jobsmod.JobStore()

print("schedules are data")
check("interval parses", jobsmod.parse_every("30m") == 1800)
try:
    jobsmod.parse_every("whenever")
    check("bad schedule refused", False)
except ValueError as e:
    check("bad schedule refused", "45s, 30m, 2h" in str(e))
job_a = store.add(name="rememberer", workflow_id="remember",
                  model="fake-model", every_seconds=60, continuity=True,
                  now=1000.0)
check("not due before its time", store.due(now=1050.0) == [])
check("due after", [j["job_id"] for j in store.due(now=1070.0)] == [job_a])
store.claim(job_a, now=1070.0)
job = store.get(job_a)
check("claim advances the schedule", job["next_run_at"] == 1130.0
      and job["last_run_at"] == 1070.0)
check("claimed job no longer due", store.due(now=1070.0) == [])
try:
    store.add(name="x", workflow_id="w", every_seconds=60, at_time="07:00")
    check("two schedules refused", False)
except ValueError:
    check("two schedules refused", True)

print("\nrun one: agent saves memory and a note, reports")
engine = FakeEngine([
    '```tool\nname: update_memory\nmemory: {"count": 1}\n```',
    '```tool\nname: append_notepad\nnote: saw one thing\n```',
    "First report.",
])
result = asyncio.run(jobsmod.execute(store, store.get(job_a), engine,
                                     workflows_dir=wf_dir,
                                     runs_dir=tmp / "runs"))
check("run done", result["status"] == "done", result["status"])
check("final output captured", result["final_output"] == "First report.")
job = store.get(job_a)
check("memory persisted", job["memory"] == '{"count": 1}', job["memory"])
check("notepad appended", "saw one thing" in job["notepad"])

print("\nrun two: memory and previous output reach the prompt")
engine = FakeEngine(["Second report."])
result = asyncio.run(jobsmod.execute(store, store.get(job_a), engine,
                                     workflows_dir=wf_dir,
                                     runs_dir=tmp / "runs"))
task = engine.seen[0][1]["content"]
check("memory injected", 'Memory: {"count": 1}' in task, task)
check("continuity injected", "Previous: First report." in task)
check("second run recorded", result["status"] == "done")

print("\nmonitor mode: unchanged input never reaches the model")
feed = ["all quiet on stand 4"]
job_b = store.add(name="watcher", workflow_id="watch", model="fake-model",
                  every_seconds=60, monitor=True)
engine = FakeEngine(["Nothing needs attention."])
r1 = asyncio.run(jobsmod.execute(store, store.get(job_b), engine,
                                 workflows_dir=wf_dir, runs_dir=tmp / "runs",
                                 extra_tools=[Observe(feed)]))
check("first look runs the model", r1["status"] == "done"
      and engine.calls == 1)
hash_one = store.get(job_b)["last_hash"]
check("reported hash persisted", len(hash_one) == 64, hash_one)

engine = FakeEngine([])          # any LLM call would pop an empty list
r2 = asyncio.run(jobsmod.execute(store, store.get(job_b), engine,
                                 workflows_dir=wf_dir, runs_dir=tmp / "runs",
                                 extra_tools=[Observe(feed)]))
check("unchanged input skips the model", r2["status"] == "no_change"
      and engine.calls == 0)
runs = store.runs(job_b)
check("no-change run logged", runs[0]["status"] == "no_change")
check("hash unmoved by a no-change run",
      store.get(job_b)["last_hash"] == hash_one)

feed[0] = "SMOKE at stand 4"
engine = FakeEngine(["Something is burning."])
r3 = asyncio.run(jobsmod.execute(store, store.get(job_b), engine,
                                 workflows_dir=wf_dir, runs_dir=tmp / "runs",
                                 extra_tools=[Observe(feed)]))
check("changed input runs the model", r3["status"] == "done"
      and engine.calls == 1)
check("hash advances on the new report",
      store.get(job_b)["last_hash"] not in ("", hash_one))

print("\nrefusals")
bad = asyncio.run(jobsmod.UpdateJobMemory(job_a).run(
    {"memory": "not json at all"}, None))
check("bad memory JSON refused", not bad.ok and "JSON object" in bad.error)
check("memory unchanged after refusal",
      store.get(job_a)["memory"] == '{"count": 1}')
ghost = store.add(name="ghost", workflow_id="no-such-workflow",
                  model="fake-model", every_seconds=60)
try:
    asyncio.run(jobsmod.execute(store, store.get(ghost), FakeEngine([]),
                                workflows_dir=wf_dir, runs_dir=tmp / "runs"))
    check("missing workflow raises", False)
except Exception:                                               # noqa: BLE001
    check("missing workflow raises", True)
try:
    store.set_enabled("nope", True)
    check("unknown job refused", False)
except KeyError:
    check("unknown job refused", True)

print("\nthe entry points: CLI, tick, and the server loop")
import contextlib                                                  # noqa: E402
import io                                                          # noqa: E402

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


# Everything defined above is long overdue by the real clock, so it is
# switched off before anything that ticks for real.
for job in store.jobs():
    store.set_enabled(job["job_id"], False)
code, out = cli(["jobs", "add", "--workflow", "remember", "--every", "30m",
                 "--name", "from-cli"])
added = [j for j in store.jobs() if j["name"] == "from-cli"]
check("cli adds a job", code == 0 and len(added) == 1
      and added[0]["every_seconds"] == 1800, out)
code, out = cli(["jobs", "list"])
check("cli lists it", code == 0 and "from-cli" in out, out[:80])
for job in added:
    store.set_enabled(job["job_id"], False)

tick_store = jobsmod.JobStore(tmp / "tick.db")
broken = tick_store.add(name="broken", workflow_id="no-such-workflow",
                        model="fake-model", every_seconds=60, now=0.0)
ticked = asyncio.run(jobsmod.tick(tick_store, FakeEngine([]),
                                  workflows_dir=wf_dir, runs_dir=tmp / "runs"))
runs = tick_store.runs(broken)
check("tick runs what is due", [r["job"]["job_id"] for r in ticked] == [broken])
check("a job that cannot start is recorded", len(runs) == 1
      and runs[0]["status"] == "failed" and runs[0]["error"], str(runs))
check("and claimed, so it is not due again", tick_store.due() == [])
tick_store.close()

print("\ntwo schedulers claim the same job at once")
# Both read the job before either writes, the interleaving that let both
# advance it and both run it. The barrier forces it every time.
import threading                                                   # noqa: E402

race_db = tmp / "race.db"
setup = jobsmod.JobStore(race_db)
racing = setup.add(name="race", workflow_id="remember", model="fake-model",
                   every_seconds=60, now=0.0)
setup.close()
barrier = threading.Barrier(2, timeout=10)
real_get = jobsmod.JobStore.get


def get_then_wait(self, job_id):
    row = real_get(self, job_id)
    barrier.wait()
    return row


jobsmod.JobStore.get = get_then_wait
won = [None, None]


def scheduler(i):
    s = jobsmod.JobStore(race_db)
    try:
        won[i] = s.claim(racing)
    finally:
        s.close()


threads = [threading.Thread(target=scheduler, args=(i,)) for i in range(2)]
for th in threads:
    th.start()
for th in threads:
    th.join()
jobsmod.JobStore.get = real_get
check("exactly one scheduler wins", sorted(won, key=str) == [False, True],
      str(won))


async def lifespan():
    # Nothing is awaited inside, so both loops are cancelled before their
    # first step and never reach Ollama or the network.
    app = create_app()
    async with app.router.lifespan_context(app):
        loop = getattr(app.state, "job_loop", None)
    return loop

job_loop = asyncio.run(lifespan())
check("startup starts the job loop", job_loop is not None)
check("shutdown cancels the job loop",
      job_loop is not None and job_loop.cancelled())

store.close()
print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
