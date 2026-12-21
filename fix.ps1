$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$utf8  = New-Object Text.UTF8Encoding($false)

function Patch([string]$path, [string]$old, [string]$new) {
    $text = Get-Content -Raw -LiteralPath $path
    $o = $old; $n = $new
    if (-not $text.Contains($o)) {
        $o = $old -replace "`r`n", "`n"
        $n = $new -replace "`r`n", "`n"
    }
    $hits = ([regex]::Matches($text, [regex]::Escape($o))).Count
    if ($hits -ne 1) { throw "$path : anchor matched $hits times, expected 1" }
    Copy-Item -LiteralPath $path -Destination "$path.$stamp.bak" -Force
    Set-Content -LiteralPath $path -Value $text.Replace($o, $n) -NoNewline
    Write-Host "  patched  $path"
}

function Step([string]$label, [string]$file, [string]$marker, [string]$old, [string]$new) {
    if ((Get-Content -Raw -LiteralPath $file).Contains($marker)) {
        Write-Host "  skip     $label (already applied)"
        return
    }
    Patch $file $old $new
}

function WriteFile([string]$path, [string]$text) {
    if (Test-Path -LiteralPath $path) {
        Copy-Item -LiteralPath $path -Destination "$path.$stamp.bak" -Force
    }
    [IO.File]::WriteAllText((Join-Path (Get-Location) $path), $text, $utf8)
    Write-Host "  wrote    $path"
}

$py = if (Test-Path 'C:\Projects\forge\.venv\Scripts\python.exe') {
    'C:\Projects\forge\.venv\Scripts\python.exe'
} else { 'python' }

Write-Host "`n1/7  parser" -ForegroundColor Cyan
$old = @'
, re.DOTALL)
'@
$new = @'
, re.DOTALL)

# Redefined rather than edited in place: the original pattern went through an
# escaping layer, so its exact bytes are not worth matching. This version takes
# the whole block body and normalises it afterwards instead of requiring a
# newline after `tool`.
TOOL_BLOCK = re.compile(
    r"```(?:tool|TOOL)[ \t]*(?P<inner>.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)

_ARG_KEYS = ("name", "path", "content", "old_text", "new_text", "command",
             "pattern", "query", "url", "args", "shell", "timeout", "glob",
             "max_bytes", "start_line", "end_line", "body", "headers",
             "method", "message", "child_id", "tool")

# Argument names worth cutting a single-line call on. Literal on purpose:
# guessing at arbitrary `key:` pairs would slice a `content:` body in half.
_ONE_LINE_SPLIT = re.compile(
    r"(?<=\s)(?=(?:%s)\s*:)" % "|".join(_ARG_KEYS), re.IGNORECASE)


def _block_body(match) -> str:
    """Normalise a captured block into `key: value` lines.

    Two shapes break the line-based argument parser and both were produced by
    real models: the whole call written on the fence line, and a real newline
    written as the two characters `\\n` because the call was copied out of a
    script. Both are repaired here rather than bounced back for a retry that
    would very likely go the same way.
    """
    inner = (match.group("inner") or "").strip()
    if "\\n" in inner and "\n" not in inner:
        inner = inner.replace("\\n", "\n")
    if "\n" not in inner:
        parts = [p.strip() for p in _ONE_LINE_SPLIT.split(inner) if p.strip()]
        first = parts[0].split(":", 1)[0].strip().lower() if parts else ""
        if len(parts) > 1 and first == "name":
            inner = "\n".join(parts)
    return inner
'@
Step 'parser' 'forge/harness/agent.py' '_block_body' $old $new

Write-Host "`n2/7  extract_tool_call" -ForegroundColor Cyan
$old = @'
def strip_tool_calls(text: str) -> str:
'@
$new = @'
def extract_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Pull the first tool call out of a reply, if there is one.

    Redefined here rather than edited in place. Deliberately forgiving: every
    shape below was produced by a real local model, and rejecting them would
    just burn a turn on a retry that would likely go the same way.
    """
    match = TOOL_BLOCK.search(text)
    if not match:
        return None
    body = _block_body(match)
    args = parse_args(body)
    name = str(args.pop("name", "")).strip()

    if not name:
        header = re.search(r"```(?:tool|TOOL)[ \t]+(\S+)", text, re.IGNORECASE)
        if header:
            name = header.group(1).strip().strip("`:")

    if not name and body:
        first, _, rest = body.partition("\n")
        candidate = first.strip().strip("`:")
        if candidate and " " not in candidate and ":" not in candidate:
            name = candidate
            args = parse_args(rest)

    return (name, args) if name else None


def strip_tool_calls(text: str) -> str:
'@
Step 'extract_tool_call' 'forge/harness/agent.py' 'body = _block_body(match)' $old $new

Write-Host "`n3/7  write requirement" -ForegroundColor Cyan
$old = @'
STUCK = (
    "{tool} has now failed {n} times in a row. Stop retrying it. Read the "
    "error text above carefully - it says what is actually wrong. If a file "
    "is missing, create it first. If you cannot make progress, give your "
    "final answer describing what is incomplete."
)
'@
$new = @'
STUCK = (
    "{tool} has now failed {n} times in a row. Stop retrying it. Read the "
    "error text above carefully - it says what is actually wrong. If a file "
    "is missing, create it first. If you cannot make progress, give your "
    "final answer describing what is incomplete."
)

# A build node that reads for twenty turns and lands having written nothing
# has done no work, and the `changed` gate then fails the run with nothing to
# explain it. These make "you must actually edit something" a property of the
# loop instead of a hope in the prompt.
WRITE_TOOLS = frozenset({"write_file", "edit_file"})
WRITE_GRACE = 8          # extra turns granted while nothing has been written
READ_BUDGET = 6          # turns of reading before the first "now write" push

READ_LEFT = (
    "You have read enough to start. Make the first edit now, then read only "
    "the lines you still need. Do not survey the rest of the project.")

WRITE_LEFT = (
    "You have used your tool budget and have not changed a file yet. Write "
    "now. Use edit_file with old_text copied exactly from what read_file "
    "gave you, or write_file for a path that does not exist yet. Do not read "
    "anything else unless an edit fails.")

WRITE_NUDGE = (
    "You have not changed any file yet. Do not describe the work - do it. "
    "Call edit_file or write_file now, using the fenced block format. "
    "Do not explain first.")
'@
Step 'constants' 'forge/harness/agent.py' 'WRITE_TOOLS = frozenset' $old $new

$old = @'
    min_tool_calls: int = 0,
    max_output_tokens: int = 2048,
'@
$new = @'
    min_tool_calls: int = 0,
    require_writes: bool = False,
    max_output_tokens: int = 2048,
'@
Step 'signature' 'forge/harness/agent.py' '    require_writes: bool = False,' $old $new

$old = @'
    nudges = 0
    fail_streak: dict[str, int] = {}

    for turn in range(max_tool_calls + 1):
'@
$new = @'
    nudges = 0
    mangled_nudges = 0
    writes = 0
    read_nagged = False
    fail_streak: dict[str, int] = {}

    # The landing is held open while nothing has been written, and capped so
    # it still terminates. Without this a build step can burn its whole budget
    # reading and return a confident summary of work it never did.
    grace = WRITE_GRACE if require_writes else 0
    hard_limit = max_tool_calls + grace

    for turn in range(hard_limit + 1):
'@
Step 'counters' 'forge/harness/agent.py' 'mangled_nudges = 0' $old $new

$old = @'
        forced = turn == max_tool_calls          # the landing: no tools left
        if forced and tools:
            messages.append({"role": "user", "content": NO_TOOLS_LEFT})
'@
$new = @'
        forced = turn >= max_tool_calls          # the landing: no tools left
        if forced and require_writes and writes == 0 and turn < hard_limit:
            forced = False
            if turn == max_tool_calls:
                messages.append({"role": "user", "content": WRITE_LEFT})
        elif (require_writes and writes == 0 and not read_nagged
                and READ_BUDGET <= turn < max_tool_calls):
            read_nagged = True
            messages.append({"role": "user", "content": READ_LEFT})
        if forced and tools:
            messages.append({"role": "user", "content": NO_TOOLS_LEFT})
'@
Step 'landing' 'forge/harness/agent.py' 'forced = turn >= max_tool_calls' $old $new

Write-Host "`n4/7  nudges" -ForegroundColor Cyan
$old = @'
            if (tools and not forced and result.tool_calls < min_tool_calls
                    and nudges < 1):
                nudges += 1
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": (
                    "You described what you would do but did not do it. "
                    "Call the tool now, using the fenced block format. "
                    "Do not explain first.")})
                if on_event:
                    await on_event("node.nudge", {"reason": "no tool call"})
                continue
'@
$new = @'
            # A block that did not parse reads as a final answer and silently
            # ends the node. Re-ask for the block before anything else.
            mangled = "```tool" in reply.lower()
            if tools and not forced and mangled and mangled_nudges < 2:
                mangled_nudges += 1
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": (
                    "Your fenced block did not parse. Send it again with the "
                    "first line exactly `name: <tool>`, one argument per "
                    "line, and nothing outside the block.")})
                if on_event:
                    await on_event("node.nudge", {"reason": "unparsed block"})
                continue

            starving = require_writes and writes == 0 and not forced
            if (tools and not forced and nudges < 1
                    and (starving or result.tool_calls < min_tool_calls)):
                nudges += 1
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": (
                    WRITE_NUDGE if starving else
                    "You described what you would do but did not do it. "
                    "Call the tool now, using the fenced block format. "
                    "Do not explain first.")})
                if on_event:
                    await on_event("node.nudge", {
                        "reason": "no write" if starving else "no tool call"})
                continue
'@
Step 'nudges' 'forge/harness/agent.py' 'starving = require_writes' $old $new

$old = @'
        result.tool_calls += 1
        result.steps.append({"tool": name, "ok": outcome.ok,
'@
$new = @'
        result.tool_calls += 1
        if outcome.ok and name in WRITE_TOOLS:
            writes += 1
        result.steps.append({"tool": name, "ok": outcome.ok,
'@
Step 'write counting' 'forge/harness/agent.py' 'if outcome.ok and name in WRITE_TOOLS:' $old $new

Write-Host "`n5/7  node field and forwarding" -ForegroundColor Cyan
$old = @'
    min_tool_calls: int = 0
    max_output_tokens: int = 2048
'@
$new = @'
    min_tool_calls: int = 0
    require_writes: bool = False           # a build step must change a file
    max_output_tokens: int = 2048
'@
Step 'node field' 'forge/harness/graph.py' 'require_writes: bool = False' $old $new

$old = @'
            min_tool_calls=node.min_tool_calls,
            max_output_tokens=node.max_output_tokens,
'@
$new = @'
            min_tool_calls=node.min_tool_calls,
            require_writes=node.require_writes,
            max_output_tokens=node.max_output_tokens,
'@
Step 'forwarding' 'forge/harness/runner.py' 'require_writes=node.require_writes,' $old $new

Write-Host "`n6/7  workflow and test" -ForegroundColor Cyan
WriteFile 'workflows/self-build.yaml' @'
name: Self build
description: Implement one change to Forge, gated on the tree actually changing.
inputs:
  goal: what to change and why

nodes:
  - id: baseline
    kind: tool
    tool: run_command
    args: { command: "python scripts/changed.py snapshot" }

  - id: build
    kind: agent
    agent: forge-dev
    needs: [baseline]
    tools: [read_file, search, write_file, edit_file, list_files, run_command, remember]
    max_tool_calls: 14
    min_tool_calls: 1
    require_writes: true
    max_output_tokens: 4096
    prompt: |
      Goal: {{goal}}

      You have 14 tool calls. Spend at most 5 of them reading, then write. The
      run is gated on the tree actually changing, so a turn that ends with
      only reads is a failed run.

      For each edit:
        1. read_file the target - use start_line and end_line if it is long
        2. edit_file with old_text copied EXACTLY from what read_file printed
        3. if the file is new, use write_file instead

      edit_file matches on exact text. Copy it from the read output rather
      than retyping it. If an edit fails, read the error and re-read the lines
      before trying again. Do not open a file you do not intend to change.

      One tool call per reply, inside a fenced block, nothing outside it.

  - id: changed
    kind: tool
    tool: run_command
    needs: [build]
    args: { command: "python scripts/changed.py check" }

  - id: verify
    kind: tool
    tool: run_command
    needs: [changed]
    args: { command: "python -m pytest -q" }
'@

WriteFile 'tests/check_require_writes.py' @'
"""require_writes must keep a build step alive until it actually writes.

Run directly: python tests/check_require_writes.py
"""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.harness.agent import extract_tool_call, run_agent
from forge.llm import Completion
from forge.registry import build_registry
from forge.tools.base import ToolContext


def check_parser() -> None:
    # The whole call on the fence line, with no newlines at all.
    got = extract_tool_call("```tool name: edit_file path: a.py old_text: x```")
    assert got == ("edit_file", {"path": "a.py", "old_text": "x"}), got

    # A real newline written as the two characters \n.
    got = extract_tool_call("```tool\\nname: read_file\\npath: a.py\\n```")
    assert got == ("read_file", {"path": "a.py"}), got

    # The documented shape must still parse.
    got = extract_tool_call("```tool\nname: read_file\npath: a.py\n```")
    assert got == ("read_file", {"path": "a.py"}), got

    assert extract_tool_call("no block here") is None


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.turns = 0

    async def chat(self, model, messages, **kw):
        self.turns += 1
        return Completion(text=self.replies.pop(0) if self.replies else "")


async def check_loop() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.py").write_text("a = 1\n", encoding="utf-8")
        (root / "b.py").write_text("b = 1\n", encoding="utf-8")
        tools = build_registry(root).subset(["read_file", "write_file"])

        read_a = "```tool\nname: read_file\npath: a.py\n```"
        read_b = "```tool\nname: read_file\npath: b.py\n```"
        engine = Scripted([
            read_a, read_b, read_a, read_b,
            "```tool\nname: write_file\npath: c.py\ncontent: c = 1\n```",
            "done",
        ])

        result = await run_agent(
            engine, "fake:latest", "You build things.", "Make c.py.",
            tools, ToolContext(workspace=root, run_id="check"),
            max_tool_calls=2, min_tool_calls=1, require_writes=True)

        assert [s for s in result.steps if s["tool"] == "write_file" and s["ok"]], \
            result.steps
        assert (root / "c.py").exists()
        # The landing was held open well past max_tool_calls=2.
        assert engine.turns > 2, engine.turns


def main() -> int:
    check_parser()
    asyncio.run(check_loop())
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'@

Write-Host "`n7/7  gitignore" -ForegroundColor Cyan
if (-not (Select-String -Path .gitignore -Pattern '^\.changed-snapshot$' -Quiet -ErrorAction SilentlyContinue)) {
    Add-Content -LiteralPath .gitignore -Value ".changed-snapshot"
    Write-Host "  added    .changed-snapshot"
}

Write-Host "`n--- pytest ---" -ForegroundColor Yellow
& $py -m pytest -q
Write-Host "`n--- validate ---" -ForegroundColor Yellow
& $py -m forge.cli validate workflows\self-build.yaml