"""Scheduled jobs: workflows on a clock, that learn between runs.

This is the trigger executor the README listed as not built. A job names a
workflow, a schedule (an interval or a daily time - deliberately no cron
expressions), and three kinds of continuity:

  * memory       - a JSON object the job's agents can replace via the
                   update_memory tool; injected into every run as {{memory}}
  * continuity   - the previous run's final output, injected as
                   {{previous_output}}
  * notepad      - freeform text the job appends to via append_notepad;
                   durable, never injected, readable from the CLI and API

Monitor mode goes one step further: before the first agent step runs, the
harness hashes what the run's TOOL nodes observed (the page, the API
response, the query result). If it matches the hash of what was last
reported, the agent steps are skipped entirely - no LLM call - and the run
is logged as no-change. The hash lives on the job row, so deduplication
survives restarts; it advances only when a run actually reports.

Job definitions live in the state database under ~/.forge, inside the
protected set from forge/approvals.py: an agent that tries to rewrite its
own schedule through the file tools is queued for approval like any other
standing-orders write.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from forge import state
from forge.harness.graph import load
from forge.harness.runner import Runner
from forge.tools.base import ToolContext, ToolResult, ToolSpec
from forge.tools.registry import build_registry

HOME = Path.home() / ".forge"


def parse_every(text: str) -> int:
    """'45s', '30m', '2h', '1d' -> seconds. Anything else is refused."""
    m = re.fullmatch(r"(\d+)\s*([smhd])", text.strip().lower())
    if not m:
        raise ValueError(
            f"'{text}' is not a schedule. Intervals look like 45s, 30m, 2h "
            f"or 1d; a daily time looks like 07:30 (use --at).")
    seconds = int(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]
    if seconds < 30:
        raise ValueError("The shortest schedule is 30 seconds.")
    return seconds


def _next_at(at_time: str, now: float) -> float:
    """The next local-time occurrence of HH:MM after `now`."""
    m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", at_time.strip())
    if not m:
        raise ValueError(f"'{at_time}' is not a time. Use HH:MM, e.g. 07:30.")
    t = time.localtime(now)
    candidate = time.mktime((t.tm_year, t.tm_mon, t.tm_mday,
                             int(m.group(1)), int(m.group(2)), 0, 0, 0, -1))
    if candidate <= now:
        candidate += 86_400
    return candidate


class JobStore:
    def __init__(self, path=None):
        self._db = state.connect(path)

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------- define --
    def add(self, *, name: str, workflow_id: str, inputs: dict | None = None,
            model: str = "", every_seconds: int | None = None,
            at_time: str | None = None, continuity: bool = False,
            monitor: bool = False, now: float | None = None) -> str:
        if (every_seconds is None) == (at_time is None):
            raise ValueError("A job needs exactly one schedule: an interval "
                             "or a daily time.")
        now = time.time() if now is None else now
        next_run = (now + every_seconds if every_seconds is not None
                    else _next_at(at_time, now))
        job_id = state.new_id()
        self._db.execute(
            "INSERT INTO scheduled_jobs (job_id, name, workflow_id, inputs, "
            "model, every_seconds, at_time, continuity, monitor, next_run_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (job_id, name, workflow_id, json.dumps(inputs or {}), model,
             every_seconds, at_time, int(continuity), int(monitor), next_run))
        self._db.commit()
        return job_id

    def jobs(self) -> list[dict]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM scheduled_jobs ORDER BY name")]

    def get(self, job_id: str) -> dict[str, Any] | None:
        r = self._db.execute("SELECT * FROM scheduled_jobs WHERE job_id = ?",
                             (job_id,)).fetchone()
        return dict(r) if r else None

    def set_enabled(self, job_id: str, enabled: bool) -> None:
        self._touch(job_id, "enabled = ?", (int(enabled),))

    def remove(self, job_id: str) -> None:
        """A human act, from the CLI or UI. Run history is kept."""
        cur = self._db.execute("DELETE FROM scheduled_jobs WHERE job_id = ?",
                               (job_id,))
        if cur.rowcount == 0:
            raise KeyError(f"No job '{job_id}'.")
        self._db.commit()

    # ----------------------------------------------------------- schedule --
    def due(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM scheduled_jobs WHERE enabled = 1 AND "
            "next_run_at IS NOT NULL AND next_run_at <= ? ORDER BY next_run_at",
            (now,))]

    def claim(self, job_id: str, now: float | None = None) -> bool:
        """Advance the schedule BEFORE running, so a crash mid-run cannot
        make the scheduler spin on the same job. Returns whether this caller
        won the job.

        Two schedulers, or the server loop and `forge jobs tick`, can both
        see a job as due. The update only lands if next_run_at still holds
        the value this caller read, so exactly one of them advances it, and
        only that one runs the job."""
        job = self.get(job_id)
        if job is None:
            raise KeyError(f"No job '{job_id}'.")
        now = time.time() if now is None else now
        next_run = (now + job["every_seconds"]
                    if job["every_seconds"] is not None
                    else _next_at(job["at_time"], now))
        cur = self._db.execute(
            "UPDATE scheduled_jobs SET last_run_at = ?, next_run_at = ?, "
            "updated_at = CURRENT_TIMESTAMP "
            "WHERE job_id = ? AND next_run_at IS ?",
            (now, next_run, job_id, job["next_run_at"]))
        self._db.commit()
        return cur.rowcount == 1

    # ----------------------------------------------------------- learning --
    def set_memory(self, job_id: str, memory: str) -> None:
        data = json.loads(memory)
        if not isinstance(data, dict):
            raise ValueError("Job memory must be a JSON object.")
        self._touch(job_id, "memory = ?", (json.dumps(data),))

    def append_notepad(self, job_id: str, text: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M")
        self._touch(job_id, "notepad = notepad || ?", (f"[{stamp}] {text}\n",))

    def set_last_hash(self, job_id: str, observed_hash: str) -> None:
        self._touch(job_id, "last_hash = ?", (observed_hash,))

    def _touch(self, job_id: str, assignment: str, values: tuple) -> None:
        cur = self._db.execute(
            f"UPDATE scheduled_jobs SET {assignment}, "
            f"updated_at = CURRENT_TIMESTAMP WHERE job_id = ?",
            (*values, job_id))
        if cur.rowcount == 0:
            raise KeyError(f"No job '{job_id}'.")
        self._db.commit()

    # -------------------------------------------------------------- runs --
    def start_run(self, job_id: str, run_id: str) -> str:
        job_run_id = state.new_id()
        self._db.execute(
            "INSERT INTO job_runs (job_run_id, job_id, run_id) VALUES (?, ?, ?)",
            (job_run_id, job_id, run_id))
        self._db.commit()
        return job_run_id

    def finish_run(self, job_run_id: str, *, status: str,
                   final_output: str = "", observed_hash: str = "",
                   error: str = "") -> None:
        cur = self._db.execute(
            "UPDATE job_runs SET status = ?, final_output = ?, "
            "observed_hash = ?, error = ?, ended_at = CURRENT_TIMESTAMP "
            "WHERE job_run_id = ?",
            (status, final_output, observed_hash, error[:2000], job_run_id))
        if cur.rowcount == 0:
            raise KeyError(f"No job run '{job_run_id}'.")
        self._db.commit()

    def runs(self, job_id: str, limit: int = 20) -> list[dict]:
        # rowid breaks same-second ties; it is the one SQLite-ism in here.
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM job_runs WHERE job_id = ? "
            "ORDER BY started_at DESC, rowid DESC LIMIT ?", (job_id, limit))]

    def last_final_output(self, job_id: str) -> str:
        r = self._db.execute(
            "SELECT final_output FROM job_runs WHERE job_id = ? AND "
            "status = 'done' AND final_output != '' "
            "ORDER BY started_at DESC, rowid DESC LIMIT 1", (job_id,)).fetchone()
        return r["final_output"] if r else ""


# ------------------------------------------------------------ job tools ----
class UpdateJobMemory:
    spec = ToolSpec(
        name="update_memory",
        description=("Replace this job's persistent memory with a JSON "
                     "object. The next run receives it as {{memory}}."),
        parameters={
            "type": "object",
            "properties": {
                "memory": {"type": "string",
                           "description": 'A JSON object, e.g. {"seen": 3}.'},
            },
            "required": ["memory"],
        },
    )

    def __init__(self, job_id: str, path=None):
        self._job_id, self._path = job_id, path

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = str(args.get("memory", "")).strip()
        store = JobStore(self._path)
        try:
            store.set_memory(self._job_id, raw)
        except (ValueError, json.JSONDecodeError):
            return ToolResult(False, error=(
                'Memory must be one JSON object, e.g. {"count": 2}. '
                "Nothing was saved."))
        finally:
            store.close()
        return ToolResult(True, output="Memory saved for the next run.")


class AppendJobNotepad:
    spec = ToolSpec(
        name="append_notepad",
        description=("Append a line to this job's durable notepad. The "
                     "notepad is never injected into runs; people read it."),
        parameters={
            "type": "object",
            "properties": {
                "note": {"type": "string", "description": "The line to add."},
            },
            "required": ["note"],
        },
    )

    def __init__(self, job_id: str, path=None):
        self._job_id, self._path = job_id, path

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        note = str(args.get("note", "")).strip()
        if not note:
            return ToolResult(False, error="The note was empty.")
        store = JobStore(self._path)
        try:
            store.append_notepad(self._job_id, note)
        finally:
            store.close()
        return ToolResult(True, output="Noted.")


# -------------------------------------------------------------- execute ----
def final_output(runner: Runner) -> str:
    """What this run concluded: the last finished node's text output."""
    for node in reversed(runner.wf.nodes):
        if node.status == "done":
            value = runner.state.channels.get(node.id, {}).get(node.output or "text")
            if isinstance(value, str) and value.strip():
                return value
    return ""


async def execute(store: JobStore, job: dict, engine, *,
                  workflows_dir: Path = Path("workflows"),
                  runs_dir: Path = HOME / "runs",
                  context_window: int = 16384,
                  extra_tools: list | None = None) -> dict:
    """Run one job now: inject its memory and continuity, run the workflow,
    record what happened, and advance the monitor hash only on a report."""
    wf = load(workflows_dir / f"{job['workflow_id']}.yaml")
    inputs = dict(json.loads(job["inputs"] or "{}"))
    inputs["memory"] = job["memory"]
    if job["continuity"]:
        inputs["previous_output"] = store.last_final_output(job["job_id"])

    model = job["model"]
    router = None
    if model == "auto":
        from forge.routing import Router, RoutingStore
        from forge.routing import seed as routing_seed
        rstore = RoutingStore()
        await routing_seed.sync(rstore, engine)
        router = Router(rstore)
        model = ""

    run_id = time.strftime("%Y%m%d-%H%M%S")
    while (runs_dir / run_id).exists():
        run_id += "a"
    run_dir = runs_dir / run_id
    workspace = run_dir / "workspace"

    registry = build_registry(workspace)
    registry.register(UpdateJobMemory(job["job_id"]))
    registry.register(AppendJobNotepad(job["job_id"]))
    for tool in extra_tools or []:
        registry.register(tool)

    runner = Runner(wf, engine=engine, tools=registry, workspace=workspace,
                    run_dir=run_dir, default_model=model,
                    context_window=context_window, inputs=inputs,
                    workflow_id=job["workflow_id"], router=router,
                    monitor=bool(job["monitor"]),
                    monitor_hash=job["last_hash"])

    job_run_id = store.start_run(job["job_id"], run_id)
    run_state = await runner.run()
    final = final_output(runner)
    status = "no_change" if run_state.no_change else run_state.status
    store.finish_run(job_run_id, status=status,
                     final_output="" if status == "no_change" else final,
                     observed_hash=runner.observed_hash,
                     error=run_state.error)
    if status == "done" and runner.observed_hash:
        # The hash of what was last REPORTED. A failed run does not advance
        # it, so the next run looks at the same input again.
        store.set_last_hash(job["job_id"], runner.observed_hash)
    return {"job_run_id": job_run_id, "run_id": run_id, "status": status,
            "final_output": final}


async def tick(store: JobStore, engine, **execute_kwargs) -> list[dict]:
    """One pass over whatever is due: claim, then run. Shared by `forge jobs
    tick` and the server's due-job loop, so the two schedule identically.

    The claim advances the schedule BEFORE the run, so a crash mid-run cannot
    make a scheduler spin on the same job, and a job another scheduler has
    already claimed is left to it. A job that raises before its
    harness starts (a workflow that will not load) is still recorded as a
    failed run, so the attempt shows in its history.
    """
    results = []
    for job in store.due():
        if not store.claim(job["job_id"]):
            continue            # another scheduler claimed it first
        try:
            result = await execute(store, job, engine, **execute_kwargs)
        except Exception as e:                                  # noqa: BLE001
            run_row = store.start_run(job["job_id"], "")
            store.finish_run(run_row, status="failed", error=str(e))
            result = {"job_run_id": run_row, "run_id": "", "status": "failed",
                      "final_output": "", "error": str(e)}
        results.append({"job": job, **result})
    return results
