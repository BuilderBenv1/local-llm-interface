"""Protected instruction writes: agents propose, people apply.

What is pinned here, and why it matters:
  * an agent write into workflows/ or agents/ never lands - it is queued
    with a diff, and the agent is told plainly, without failing its step
  * ordinary workspace writes are untouched by the guard
  * approval applies the queued content; rejection leaves no trace on disk;
    neither can be decided twice
  * ~/.forge is protected, EXCEPT the run scratch areas agents are supposed
    to write - and a file that does not exist yet is protected by its
    directory (deny by default)
  * a person can actually drain the queue: a write to agents/ queued by the
    file tools lands through `forge approvals <id>` and through the API
"""
import asyncio
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import forge.state as state                                        # noqa: E402

tmp = Path(tempfile.mkdtemp())
state.DB_PATH = tmp / "state.db"

from forge.approvals import ApprovalStore, protection_reason       # noqa: E402
from forge.tools import files                                      # noqa: E402
from forge.tools.base import ToolContext                           # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


project = tmp / "project"
(project / "workflows").mkdir(parents=True)
(project / "agents").mkdir()
os.chdir(project)      # protection_reason takes the project from the cwd

tools = {t.spec.name: t for t in files.build(project)}
ctx = ToolContext(workspace=project, run_id="run-1")


def run(tool, args):
    return asyncio.run(tools[tool].run(args, ctx))


print("the guard's map of the world")
check("workflows/ protected",
      protection_reason(project / "workflows" / "x.yaml") is not None)
check("a file not yet created is already protected",
      protection_reason(project / "agents" / "brand-new.yaml") is not None)
check("~/.forge protected",
      protection_reason(Path.home() / ".forge" / "presets.json") is not None)
check("run scratch space exempt",
      protection_reason(Path.home() / ".forge" / "runs" / "x" / "workspace"
                        / "a.py") is None)
check("ordinary project files untouched",
      protection_reason(project / "src" / "main.py") is None)

print("\nan agent write to standing orders is queued, not applied")
res = run("write_file", {"path": "workflows/sneaky.yaml",
                         "content": "name: sneaky"})
check("step did not fail", res.ok)
check("file never landed", not (project / "workflows" / "sneaky.yaml").exists())
check("agent told plainly", "queued for human approval" in res.output
      and "NOT changed" in res.output)
wid = res.data.get("pending_write", "")
check("pending id returned", bool(wid))

store = ApprovalStore()
rows = store.pending()
check("one open proposal", len(rows) == 1 and rows[0]["write_id"] == wid)
check("requester recorded", rows[0]["requested_by"] == "run-1")

print("\nordinary workspace writes still just work")
res = run("write_file", {"path": "src/ok.py", "content": "x = 1\n"})
check("written directly", res.ok and (project / "src" / "ok.py").exists())

print("\napproval applies exactly what was queued")
target = store.approve(wid, decided_by="cli")
check("file written on approval",
      (project / "workflows" / "sneaky.yaml").read_text(encoding="utf-8")
      == "name: sneaky")
check("path reported", target == project / "workflows" / "sneaky.yaml")
try:
    store.approve(wid, decided_by="cli")
    check("double decision refused", False)
except KeyError:
    check("double decision refused", True)

print("\nan edit to an agent definition is queued with its diff")
original = "name: builder\nprompt: |\n  Build.\n"
(project / "agents" / "builder.yaml").write_text(original, encoding="utf-8")
run("read_file", {"path": "agents/builder.yaml"})
res = run("edit_file", {"path": "agents/builder.yaml",
                        "old_text": "Build.", "new_text": "Do nothing."})
check("edit queued", res.ok and "queued" in res.output)
check("file unchanged",
      (project / "agents" / "builder.yaml").read_text(encoding="utf-8")
      == original)
wid2 = res.data["pending_write"]
row = store.get(wid2)
check("diff shows the change", "-  Build." in row["diff"]
      and "+  Do nothing." in row["diff"])

print("\nrejection leaves no trace on disk")
store.reject(wid2, decided_by="cli", note="nice try")
check("file still original",
      (project / "agents" / "builder.yaml").read_text(encoding="utf-8")
      == original)
row = store.get(wid2)
check("decision recorded", row["status"] == "rejected"
      and row["note"] == "nice try")
try:
    store.reject("no-such-id", decided_by="cli")
    check("unknown id refused", False)
except KeyError:
    check("unknown id refused", True)

print("\na person applies the queue from the CLI and the API")
# Without these entry points the guard still queues, and nothing can ever
# apply what it queued.
import contextlib                                                  # noqa: E402
import io                                                          # noqa: E402

import httpx                                                       # noqa: E402

from forge.cli import main as forge_main                           # noqa: E402
from forge.server.app import create_app                            # noqa: E402


def cli_main(argv):
    """Run the CLI in-process. argparse exits on an unknown command, and that
    must fail the case rather than end the script."""
    try:
        return forge_main(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1


res = run("write_file", {"path": "agents/via-cli.yaml",
                         "content": "name: via-cli"})
cli_id = res.data["pending_write"]
listing = io.StringIO()
with contextlib.redirect_stdout(listing):
    listed = cli_main(["approvals"])
check("cli lists the queue", listed == 0 and cli_id in listing.getvalue(),
      listing.getvalue()[:80])
with contextlib.redirect_stdout(io.StringIO()):
    code = cli_main(["approvals", cli_id])
landed = project / "agents" / "via-cli.yaml"
check("cli approval lands the write", code == 0 and landed.exists()
      and landed.read_text(encoding="utf-8") == "name: via-cli")
res = run("write_file", {"path": "agents/cli-no.yaml", "content": "name: no"})
with contextlib.redirect_stdout(io.StringIO()):
    code = cli_main(["approvals", res.data["pending_write"], "--reject"])
check("cli rejection leaves no file", code == 0
      and not (project / "agents" / "cli-no.yaml").exists()
      and store.get(res.data["pending_write"])["status"] == "rejected")

res = run("write_file", {"path": "agents/via-api.yaml",
                         "content": "name: via-api"})
api_id = res.data["pending_write"]


async def through_api():
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://forge") as client:
        listed = (await client.get("/api/approvals")).json()
        decided = await client.post(f"/api/approvals/{api_id}",
                                    json={"decision": "approve"})
        again = await client.post(f"/api/approvals/{api_id}",
                                  json={"decision": "approve"})
        bad = await client.post(f"/api/approvals/{api_id}",
                                json={"decision": "maybe"})
        return listed, decided, again, bad

listed, decided, again, bad = asyncio.run(through_api())
check("api lists the queue", isinstance(listed, list)
      and any(r["write_id"] == api_id for r in listed)
      and all("proposed" not in r for r in listed))
landed = project / "agents" / "via-api.yaml"
check("api approval lands the write", decided.status_code == 200
      and landed.exists()
      and landed.read_text(encoding="utf-8") == "name: via-api",
      decided.text[:80])
check("api refuses a second decision", again.status_code == 404)
check("api refuses an unknown decision", bad.status_code == 400)

store.close()
print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
