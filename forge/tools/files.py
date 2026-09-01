"""Filesystem tools, jailed to the run's workspace.

Two invariants here are not optional, and both come from measurement rather
than taste:

  * write_file refuses to overwrite an existing file. In one study of a small
    model on a coding benchmark this guard fired on 57% of exercises - a small
    model tries to clobber working code more than half the time.
  * edit_file refuses to touch a file that has not been read in this node, so
    the edit is made against the file's actual current text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forge import approvals
from forge.tools.base import Tool, ToolContext, ToolResult, ToolSpec, safe_path

MAX_READ_BYTES = 400_000
MAX_LINES = 2_000


def check_syntax(path: str, content: str) -> str | None:
    """Return a problem description, or None if the content is fine.

    Rejecting a write that produces a broken file is worth more than it looks:
    the file never lands, and the model gets a precise error while it still has
    the context to fix it. Without this, a stray escaped quote becomes a broken
    project that only surfaces when someone runs the tests by hand.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        import ast
        try:
            ast.parse(content)
        except SyntaxError as e:
            return (f"line {e.lineno}: {e.msg}. Write plain Python. Do not "
                    f"escape quotes as \\\" - write \" directly.")
    elif suffix == ".json":
        import json as _json
        try:
            _json.loads(content)
        except ValueError as e:
            return f"not valid JSON: {e}"
    return None


@dataclass
class _ReadTracker:
    """Which files this node has read, and what they looked like."""
    seen: dict[str, str] = field(default_factory=dict)


class ReadFile:
    spec = ToolSpec(
        name="read_file",
        description="Read a text file from the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace."},
                "start_line": {"type": "integer", "description": "First line to read, 1-based."},
                "end_line": {"type": "integer", "description": "Last line to read."},
            },
            "required": ["path"],
        },
    )

    def __init__(self, tracker: _ReadTracker):
        self._tracker = tracker

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            target = safe_path(ctx.workspace, str(args.get("path", "")))
        except ValueError as e:
            return ToolResult(False, error=str(e))
        if not target.exists():
            return ToolResult(False, error=f"'{args.get('path')}' does not exist.")
        if target.is_dir():
            return ToolResult(False, error=f"'{args.get('path')}' is a folder, not a file.")
        if target.stat().st_size > MAX_READ_BYTES:
            return ToolResult(False, error=(
                f"'{args.get('path')}' is too large to read in one go. "
                f"Use start_line and end_line."))
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return ToolResult(False, error=f"Could not read the file: {e}")

        self._tracker.seen[str(target)] = text

        lines = text.splitlines()
        start = max(1, int(args.get("start_line") or 1))
        end = int(args.get("end_line") or min(len(lines), start + MAX_LINES - 1))
        end = min(end, len(lines), start + MAX_LINES - 1)
        window = lines[start - 1:end]
        numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(window, start))
        suffix = ""
        if end < len(lines):
            suffix = f"\n\n[showing lines {start}-{end} of {len(lines)}]"
        return ToolResult(True, output=numbered + suffix,
                          data={"lines": len(lines), "path": str(target)})


class WriteFile:
    spec = ToolSpec(
        name="write_file",
        description=("Create a NEW file. Fails if the file already exists - "
                     "use edit_file to change an existing file."),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace."},
                "content": {"type": "string", "description": "The complete file contents."},
            },
            "required": ["path", "content"],
        },
    )

    def __init__(self, tracker: _ReadTracker, allow_overwrite: bool = False):
        self._tracker = tracker
        self._allow_overwrite = allow_overwrite

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw_path = str(args.get("path", ""))
        content = args.get("content")
        if content is None:
            return ToolResult(False, error="No content was supplied.")
        try:
            target = safe_path(ctx.workspace, raw_path)
        except ValueError as e:
            return ToolResult(False, error=str(e))

        if target.exists() and not self._allow_overwrite:
            return ToolResult(False, error=(
                f"'{raw_path}' already exists. Read it with read_file, then "
                f"change it with edit_file. Do not overwrite working code."))

        problem = check_syntax(raw_path, str(content))
        if problem is not None:
            return ToolResult(False, error=(
                f"'{raw_path}' was not written because it is not valid: "
                f"{problem} Send the corrected file."))

        queued = approvals.intercept(target, raw_path, str(content),
                                     "write_file", ctx)
        if queued is not None:
            return queued

        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.write_text(str(content), encoding="utf-8")
        except OSError as e:
            return ToolResult(False, error=f"Could not write the file: {e}")

        self._tracker.seen[str(target)] = str(content)
        await ctx.event("artifact", {"path": raw_path, "action": "create",
                                     "bytes": len(str(content))})
        lines = str(content).count("\n") + 1
        return ToolResult(True, output=f"Wrote {raw_path} ({lines} lines).",
                          data={"path": raw_path, "lines": lines})


class EditFile:
    spec = ToolSpec(
        name="edit_file",
        description=("Replace an exact stretch of text in an existing file. "
                     "Read the file first."),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace."},
                "old_text": {"type": "string",
                             "description": "Exact text to replace, copied from the file."},
                "new_text": {"type": "string", "description": "Replacement text."},
            },
            "required": ["path", "old_text", "new_text"],
        },
    )

    def __init__(self, tracker: _ReadTracker):
        self._tracker = tracker

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw_path = str(args.get("path", ""))
        old = str(args.get("old_text", ""))
        new = str(args.get("new_text", ""))
        try:
            target = safe_path(ctx.workspace, raw_path)
        except ValueError as e:
            return ToolResult(False, error=str(e))
        if not target.exists():
            return ToolResult(False, error=f"'{raw_path}' does not exist.")
        if str(target) not in self._tracker.seen:
            return ToolResult(False, error=(
                f"Read '{raw_path}' with read_file before editing it, so the "
                f"replacement matches the file's current text."))
        if not old:
            return ToolResult(False, error="old_text was empty.")

        text = target.read_text(encoding="utf-8", errors="replace")
        matched, replaced = _apply_edit(text, old, new)
        if matched is None:
            return ToolResult(False, error=(
                f"That exact text was not found in '{raw_path}'. Read the file "
                f"again and copy the text to replace exactly as it appears, "
                f"including indentation."))
        if matched == "ambiguous":
            return ToolResult(False, error=(
                f"That text appears more than once in '{raw_path}'. Include "
                f"more surrounding lines so the match is unique."))

        problem = check_syntax(raw_path, replaced)
        if problem is not None:
            return ToolResult(False, error=(
                f"That edit would break '{raw_path}': {problem} "
                f"The file has not been changed."))

        queued = approvals.intercept(target, raw_path, replaced,
                                     "edit_file", ctx)
        if queued is not None:
            return queued

        target.write_text(replaced, encoding="utf-8")
        self._tracker.seen[str(target)] = replaced
        await ctx.event("artifact", {"path": raw_path, "action": "modify",
                                     "bytes": len(replaced)})
        return ToolResult(True, output=f"Edited {raw_path} ({matched} match).",
                          data={"path": raw_path, "strategy": matched})


def _apply_edit(text: str, old: str, new: str) -> tuple[str | None, str]:
    """Exact match, then progressively more forgiving ones.

    Small models reproduce indentation and trailing whitespace unreliably, and
    an edit that fails purely on whitespace is a wasted turn. Each fallback is
    still anchored on the full block, so it cannot match something unrelated.
    """
    count = text.count(old)
    if count == 1:
        return "exact", text.replace(old, new)
    if count > 1:
        return "ambiguous", text

    # line-trimmed: ignore leading/trailing whitespace per line
    old_lines = [ln.strip() for ln in old.strip().splitlines()]
    text_lines = text.splitlines()
    stripped = [ln.strip() for ln in text_lines]
    hits = []
    for i in range(len(stripped) - len(old_lines) + 1):
        if stripped[i:i + len(old_lines)] == old_lines:
            hits.append(i)
    if len(hits) == 1:
        i = hits[0]
        indent = text_lines[i][:len(text_lines[i]) - len(text_lines[i].lstrip())]
        new_block = "\n".join(indent + ln if ln.strip() else ln
                              for ln in new.splitlines())
        merged = text_lines[:i] + new_block.splitlines() + text_lines[i + len(old_lines):]
        return "whitespace-tolerant", "\n".join(merged) + ("\n" if text.endswith("\n") else "")
    if len(hits) > 1:
        return "ambiguous", text
    return None, text


class ListFiles:
    spec = ToolSpec(
        name="list_files",
        description="List files in the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Folder to list. Defaults to the workspace root."},
            },
            "required": [],
        },
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            root = safe_path(ctx.workspace, str(args.get("path") or "."))
        except ValueError as e:
            return ToolResult(False, error=str(e))
        if not root.exists():
            return ToolResult(False, error=f"'{args.get('path')}' does not exist.")
        skip = {"__pycache__", "node_modules", ".git", ".venv", "dist", "build"}
        entries = []
        for p in sorted(root.rglob("*")):
            if any(part in skip for part in p.parts):
                continue
            if p.is_file():
                entries.append(f"{p.relative_to(ctx.workspace).as_posix()}  "
                               f"({p.stat().st_size} bytes)")
            if len(entries) >= 400:
                entries.append("... (truncated)")
                break
        return ToolResult(True, output="\n".join(entries) or "(empty)",
                          data={"count": len(entries)})


def build(workspace: Path, allow_overwrite: bool = False) -> list[Tool]:
    """File tools share one read-tracker, so read-before-edit works across them."""
    tracker = _ReadTracker()
    return [ReadFile(tracker), WriteFile(tracker, allow_overwrite),
            EditFile(tracker), ListFiles()]
