"""Protected instruction writes: agents propose, people apply.

An agent must not be able to silently rewrite its own standing orders. The
protected set is the material that decides what agents ARE and DO between
runs: agent definitions, workflow and template YAML in the project, and
everything Forge keeps under ~/.forge - presets, the state and routing
databases, and whatever future features put there. Protection is by
directory, so anything newly added under a protected root is protected from
birth: deny by default.

An agent-initiated write that lands inside the set is intercepted at the
file-tool layer: the proposed content and its diff are stored as a pending
approval, the file is not touched, and the agent is told so plainly. A person
approves (which applies the content as it was queued) or rejects, from the
CLI or the frontend. Direct human edits - an editor, the web UI's own save
endpoints - never pass through the tool layer and are unaffected.

The run scratch areas under ~/.forge (runs/, ask/, staging/) are exempt:
they are the surface agents are SUPPOSED to write, and the workspace jail in
tools/base.safe_path already confines each run to its own.

Known limit: run_command executes allowlisted binaries whose own writes are
not mediated here; the allowlist and the workspace jail bound that today.
"""
from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from forge import state
from forge.tools.base import ToolContext, ToolResult

HOME = Path.home() / ".forge"

# ~/.forge subtrees that are agent scratch space by design.
EXEMPT = ("runs", "ask", "staging")

# Project directories that hold standing orders.
PROJECT_ROOTS = (
    ("agents", "agent definitions"),
    ("workflows", "workflow definitions"),
    ("templates", "workflow templates"),
)


def protection_reason(target: Path, project: Path | None = None) -> str | None:
    """Why this path is protected, or None if it is not.

    `project` is the directory the standing orders live in - the process's
    working directory everywhere Forge actually runs (CLI and server both
    start there).
    """
    t = Path(target).resolve()
    home = HOME.resolve()
    for sub in EXEMPT:
        d = home / sub
        if t == d or d in t.parents:
            return None
    if t == home or home in t.parents:
        return "Forge state under ~/.forge"
    root = (project or Path(".")).resolve()
    for name, label in PROJECT_ROOTS:
        d = root / name
        if t == d or d in t.parents:
            return label
    return None


def intercept(target: Path, display: str, proposed: str, tool: str,
              ctx: ToolContext) -> ToolResult | None:
    """The choke point the file tools call before any write.

    None means "not protected, write normally". A ToolResult means the write
    was queued instead: ok=True on purpose, because a queued proposal is this
    tool call doing exactly what the system wants - failing the step would
    punish the agent into retrying a write that will never be allowed through.
    """
    reason = protection_reason(target)
    if reason is None:
        return None
    current = ""
    if target.exists():
        current = target.read_text(encoding="utf-8", errors="replace")
    store = ApprovalStore()
    try:
        write_id = store.propose(
            path=str(target), display_path=display, reason=reason, tool=tool,
            proposed=proposed, diff=_diff(current, proposed, display),
            requested_by=ctx.run_id)
    finally:
        store.close()
    return ToolResult(True, output=(
        f"'{display}' is protected ({reason}). The file was NOT changed. "
        f"Your proposed change is queued for human approval as {write_id}. "
        f"Do not retry this write; continue with the rest of the task."),
        data={"pending_write": write_id, "applied": False})


def _diff(current: str, proposed: str, display: str) -> str:
    return "".join(difflib.unified_diff(
        current.splitlines(keepends=True),
        proposed.splitlines(keepends=True),
        fromfile=f"a/{display}", tofile=f"b/{display}"))


class ApprovalStore:
    def __init__(self, path: str | Path | None = None):
        self._db = state.connect(path)

    def close(self) -> None:
        self._db.close()

    def propose(self, *, path: str, display_path: str, reason: str, tool: str,
                proposed: str, diff: str, requested_by: str = "") -> str:
        write_id = state.new_id()
        self._db.execute(
            "INSERT INTO pending_writes (write_id, path, display_path, reason,"
            " tool, proposed, diff, requested_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (write_id, path, display_path, reason, tool, proposed, diff,
             requested_by))
        self._db.commit()
        return write_id

    def pending(self) -> list[dict]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM pending_writes WHERE status = 'open' "
            "ORDER BY created_at")]

    def get(self, write_id: str) -> dict[str, Any] | None:
        r = self._db.execute("SELECT * FROM pending_writes WHERE write_id = ?",
                             (write_id,)).fetchone()
        return dict(r) if r else None

    def approve(self, write_id: str, decided_by: str, note: str = "") -> Path:
        """Apply the queued content - a human act, so it writes directly."""
        row = self._decide(write_id, "approved", decided_by, note)
        target = Path(row["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(row["proposed"], encoding="utf-8")
        return target

    def reject(self, write_id: str, decided_by: str, note: str = "") -> None:
        self._decide(write_id, "rejected", decided_by, note)

    def _decide(self, write_id: str, status: str, decided_by: str,
                note: str) -> dict:
        row = self.get(write_id)
        if row is None or row["status"] != "open":
            raise KeyError(f"No open pending write '{write_id}'.")
        self._db.execute(
            "UPDATE pending_writes SET status = ?, decided_by = ?, "
            "decided_at = CURRENT_TIMESTAMP, "
            "note = CASE WHEN ? = '' THEN note ELSE ? END WHERE write_id = ?",
            (status, decided_by, note, note, write_id))
        self._db.commit()
        return row
