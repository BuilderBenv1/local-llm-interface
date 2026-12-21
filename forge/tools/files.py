"""Filesystem tools, jailed to the run's workspace.

Four invariants here are not optional, and all come from measurement rather
than taste:

  * write_file refuses to overwrite an existing file. In one study of a small
    model on a coding benchmark this guard fired on 57% of exercises - a small
    model tries to clobber working code more than half the time.
  * edit_file refuses to touch a file that has not been read in this node, so
    the edit is made against the file's actual current text.
  * read_file is token-budgeted. A whole-file read is how a node used to fill
    its window in four calls; it now returns a slice and says where to resume.
    search exists so a model can find a line without reading a file at all.
  * a write into protected standing orders is queued for a person, not applied.
    approvals.intercept owns that decision; the tools only have to ask.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forge import approvals
from forge.tools.base import Tool, ToolContext, ToolResult, ToolSpec, safe_path

MAX_READ_BYTES = 400_000
MAX_LINES = 2_000
READ_TOKENS = 1500          # per call, roughly; over-estimating is the safe way
SEARCH_HITS = 120
SEARCH_FILE_BYTES = 200_000
SKIP_DIRS = {"__pycache__", "node_modules", ".git", ".venv", "dist", "build",
             ".pytest_cache", ".mypy_cache", "site-packages", ".next"}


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


def _tokens(line: str) -> int:
    return max(1, len(line) // 3)


class ReadFile:
    spec = ToolSpec(
        name="read_file",
        description=("Read part of a text file from the workspace. Returns a "
                     "token-budgeted slice and says how many lines remain. Use "
                     "search first when you only need one function."),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace."},
                "start_line": {"type": "integer", "description": "First line to read, 1-based."},
                "end_line": {"type": "integer", "description": "Last line to read."},
                "tokens": {"type": "integer",
                           "description": "Roughly how many tokens to return. Default 1500."},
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
                f"'{args.get('path')}' is too large to read. Use search to find "
                f"what you need, then read a line range."))
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            return ToolResult(False, error=f"Could not read the file: {e}")

        # The tracker holds the whole file, so read-before-edit is satisfied
        # even when only a slice was shown.
        self._tracker.seen[str(target)] = text

        lines = text.splitlines() or [""]
        start = max(1, int(args.get("start_line") or 1))
        if start > len(lines):
            return ToolResult(False, error=(
                f"'{args.get('path')}' has {len(lines)} lines; {start} is past the end."))
        budget = int(args.get("tokens") or READ_TOKENS)
        hard_end = int(args.get("end_line") or len(lines))

        window: list[str] = []
        used = 0
        for i in range(start - 1, min(len(lines), hard_end)):
            cost = _tokens(lines[i])
            if window and used + cost > budget:
                break
            window.append(lines[i])
            used += cost
            if len(window) >= MAX_LINES:
                break

        end = start + len(window) - 1
        numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(window, start))
        if end < len(lines):
            numbered += (f"\n\n[lines {start}-{end} of {len(lines)}. "
                         f"Continue with start_line={end + 1}.]")
        return ToolResult(True, output=numbered,
                          data={"lines": len(lines), "path": str(target),
                                "showing": [start, end]})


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

        # Protected standing orders are queued for a person rather than applied.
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
        if matched is None and "\\n" in old:
            # Copied out of a script rather than out of the file, so newlines
            # arrived as literal backslash-n. Unescape and try once, instead of
            # spending a turn on a retry the model would make identically.
            alt = old.replace("\\n", "\n").replace('\\"', '"')
            alt_matched, alt_replaced = _apply_edit(text, alt, new)
            if alt_matched and alt_matched != "ambiguous":
                matched, replaced = alt_matched, alt_replaced
        if matched is None:
            return ToolResult(False, error=(
                f"That exact text was not found in '{raw_path}'. Read the file "
                f"again and copy the text to replace exactly as it appears, "
                f"including indentation - from the read_file output, not from a "
                f"script you wrote."))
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


def _numbered(block: str) -> bool:
    """True if the block carries `12: ` prefixes from read_file output."""
    for ln in block.splitlines():
        head, sep, _ = ln.lstrip().partition(": ")
        if sep and head.isdigit():
            return True
    return False


def _un_number(block: str) -> str:
    """Strip read_file's `12: ` prefixes, keeping the code's indentation."""
    out = []
    for ln in block.splitlines():
        head, sep, rest = ln.lstrip().partition(": ")
        out.append(rest if sep and head.isdigit() else ln)
    return "\n".join(out)


def _parses(src: str) -> bool:
    """True if src is valid Python. False for YAML, Markdown and the rest."""
    import ast
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def _reindent(text: str, old: str, new: str) -> str:
    """Rebuild `new`'s indentation from its own syntax.

    Models write whole replacement blocks at column 0, or mix tabs and spaces.
    Shifting relative to the first line cannot fix that, so the block is
    re-derived instead: a line ending in `:` opens a level, a closer or an
    `else`-family line closes one. Only used when the plain replacement fails
    to parse, so a correct block is never touched.

    This is a sharp edge. Stripping and re-deriving every line knows nothing
    about multi-line strings, so a docstring was flattened, and a docstring
    line ending in `:` such as `Args:` opened a level that pushed all the code
    after it one level too deep. Lines inside a triple-quoted string are
    therefore kept as written, moved only by as much as their opening line
    moved, and never change the depth.

    A dedent with no closing keyword, such as a return after an if block, used
    to stay inside the block and still parse, so nothing rejected it. The
    model's own indentation is now a hint: a line written shallower than the
    first line at the current depth leaves that depth, as many levels as its
    indent says. Equal indent is not a dedent, or every sibling statement in a
    block written at column 0 would be flattened. A block written entirely at
    column 0 carries no hint, so a dedent inside one still cannot be seen.

    The replacement's trailing newline is kept as given. Dropping it merged
    the edit into the following line or ate a blank line.
    """
    at = text.find(old)
    line_start = text.rfind("\n", 0, at) + 1
    prefix = text[line_start:at]
    if prefix.strip():
        # Mid-line match: the first line continues an existing line, so it is
        # left unindented; later lines align under the match.
        base = " " * len(prefix)
        mid = True
    else:
        base = prefix + old[:len(old) - len(old.lstrip())]
        mid = False
    out = []
    depth = 0
    quote = ""          # the delimiter of the multi-line string we are inside
    shift = 0           # how far that string's opening line was moved
    levels: list[int] = []  # written indent of the first line at each depth
    for i, ln in enumerate(new.splitlines()):
        body = ln.strip()
        written = len(ln.expandtabs(4)) - len(ln.expandtabs(4).lstrip())
        if quote:
            out.append(" " * max(written + shift, 0) + body if body else "")
            if body.count(quote) % 2:
                quote = ""
            continue
        if not body:
            out.append("")
            continue
        # Only a depth that already has a line can be left. The first line
        # after a `:` sets its depth's level, so it never dedents.
        hinted = False
        if len(levels) > depth:
            while depth > 0 and written < levels[depth]:
                levels.pop()
                depth -= 1
                hinted = True
        # An `else` written at its `if`'s indent was already moved out by the
        # hint; taking another level off would put it one level too shallow.
        if (body.startswith((")", "]", "}", "else", "elif", "except", "finally"))
                and not hinted):
            depth = max(depth - 1, 0)
            del levels[depth + 1:]
        if len(levels) <= depth:
            levels.append(written)
        indent = 0 if (i == 0 and mid) else len(base) + depth * 4
        out.append(" " * indent + body)
        quote = next((q for q in ('"""', "'''") if body.count(q) % 2), "")
        if quote:
            shift = indent - written
        elif body.endswith(":"):
            depth += 1
    tail = "\n" if new.endswith(("\n", "\r")) else ""
    return "\n".join(out) + tail


def _apply_edit(text: str, old: str, new: str) -> tuple[str | None, str]:
    """Exact match, then progressively more forgiving ones.

    Small models reproduce indentation and trailing whitespace unreliably, and
    an edit that fails purely on whitespace is a wasted turn. Each fallback is
    still anchored on the full block, so it cannot match something unrelated.
    """
    # read_file prints `12: code`, and models copy those prefixes into
    # old_text. Drop them from both sides before anything else is tried, or
    # the exact and whitespace passes can never match.
    if _numbered(old):
        old = _un_number(old)
        new = _un_number(new)
    count = text.count(old)
    if count == 1:
        plain = text.replace(old, new, 1)
        if not _parses(text):
            return "exact", plain        # not Python; leave the text alone
        if _parses(plain):
            return "exact", plain
        # The replacement broke the parse. Retry at the block's own indent.
        shifted = text.replace(old, _reindent(text, old, new), 1)
        return ("re-indented" if _parses(shifted) else "exact"), shifted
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
                "path": {"type": "string",
                         "description": "Folder to list. Defaults to the workspace root."},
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
        # safe_path resolves, so the base has to be resolved too. Paths are
        # reported from the workspace root, because that is what read_file and
        # edit_file expect.
        base = ctx.workspace.resolve()
        entries = []
        for p in sorted(root.rglob("*")):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            if p.is_file():
                entries.append(f"{p.relative_to(base).as_posix()}  "
                               f"({p.stat().st_size} bytes)")
            if len(entries) >= 400:
                entries.append("... (truncated)")
                break
        return ToolResult(True, output="\n".join(entries) or "(empty)",
                          data={"count": len(entries)})


class Search:
    spec = ToolSpec(
        name="search",
        description=("Find a string or regular expression across the workspace. "
                     "Returns file:line and the matching line. Cheaper than "
                     "reading files to find where something lives."),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string",
                            "description": "Text to find, or a regex."},
                "path": {"type": "string",
                         "description": "Folder to search. Defaults to the workspace root."},
                "ignore_case": {"type": "boolean", "description": "Default false."},
            },
            "required": ["pattern"],
        },
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern = str(args.get("pattern", ""))
        if not pattern:
            return ToolResult(False, error="No pattern was given.")
        try:
            rx = re.compile(pattern, re.I if args.get("ignore_case") else 0)
        except re.error:
            rx = re.compile(re.escape(pattern), re.I if args.get("ignore_case") else 0)
        try:
            root = safe_path(ctx.workspace, str(args.get("path") or "."))
        except ValueError as e:
            return ToolResult(False, error=str(e))
        if not root.exists():
            return ToolResult(False, error=f"'{args.get('path')}' does not exist.")

        base = ctx.workspace.resolve()
        hits: list[str] = []
        scanned = 0
        for p in sorted(root.rglob("*")):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            if not p.is_file() or p.stat().st_size > SEARCH_FILE_BYTES:
                continue
            scanned += 1
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = p.relative_to(base).as_posix()
            for n, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{n}: {line.strip()[:160]}")
                    if len(hits) >= SEARCH_HITS:
                        break
            if len(hits) >= SEARCH_HITS:
                hits.append(f"... stopped at {SEARCH_HITS} matches")
                break
        if not hits:
            return ToolResult(True, output=f"No match in {scanned} files.",
                              data={"matches": 0})
        return ToolResult(True, output="\n".join(hits),
                          data={"matches": len(hits), "files": scanned})


def build(workspace: Path, allow_overwrite: bool = False) -> list[Tool]:
    """File tools share one read-tracker, so read-before-edit works across them."""
    tracker = _ReadTracker()
    return [ReadFile(tracker), WriteFile(tracker, allow_overwrite),
            EditFile(tracker), ListFiles(), Search()]