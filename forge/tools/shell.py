"""Running commands, on a leash.

By default the command is an argument list, the executable must be on an
allowlist, the working directory is the workspace, output is capped and there
is always a timeout. An agent that can run arbitrary shell is an agent that can
do arbitrary damage, and small models are exactly the ones you should not trust
with that.

Two escapes exist, and both keep the jail, the timeout and the output cap:

  * `shell: true` as a tool argument - per call, chosen by the model, for pipes
    and redirection. In shell mode only the first word is checked against the
    allowlist, so this is a deliberate escape hatch, never something a stray
    `|` or `&` in the command can switch on by itself.
  * a command that only exists as a shell builtin. `dir`, `cat`, `pwd` are not
    executables on Windows, so resolving them as one fails; they switch the
    call to shell mode automatically rather than burning a turn on the refusal.
"""
from __future__ import annotations

import asyncio
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forge.tools.base import ToolContext, ToolResult, ToolSpec

DEFAULT_ALLOWLIST = {
    "python", "python3", "py", "pip", "pytest", "ruff", "mypy",
    "node", "npm", "npx", "pnpm", "yarn", "tsc", "vitest", "jest",
    "git", "cargo", "go", "dotnet", "java", "mvn", "gradle",
    "echo", "curl", "where", "find", "sort", "more",
    "dir", "ls", "cat", "type", "pwd", "cd", "mkdir", "rmdir",
    "copy", "move", "del", "ren",
}

# Only meaningful inside a shell, so they force shell mode.
SHELL_ONLY = {"dir", "ls", "cat", "type", "pwd", "cd", "mkdir", "rmdir",
              "copy", "move", "del", "ren", "where", "find", "sort", "more"}

# cmd.exe names, so a Unix habit still works.
ALIASES = {"pwd": "cd", "ls": "dir", "cat": "type", "rm": "del"}

MAX_OUTPUT = 48_000

# Shell syntax. Outside quotes, any of these needs shell: true.
SHELL_SYNTAX = ("&&", "||", "|", ">", "<", ";", "`", "$(")


def _quoted(token: str) -> bool:
    return len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"


def _unquoted(raw: str) -> str:
    """The command with every quoted span removed, so a `|` inside a quoted
    `-c` string is not mistaken for a pipe."""
    out: list[str] = []
    quote = ""
    for ch in raw:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        else:
            out.append(ch)
    return "".join(out)


@dataclass
class Prepared:
    raw: str          # the command line, with any alias applied
    exe: str          # the program's bare, lower-case name
    use_shell: bool
    argv: list[str]   # empty in shell mode


def prepare(command: str, allowlist: set[str], *, shell: bool = False) -> Prepared:
    """Decide how a command runs, or raise ValueError saying why it may not.

    Shared by run_command and process_start so the two cannot drift apart. A
    shell is used only when asked for or when the program is a shell builtin;
    shell syntax without shell: true is refused rather than quietly switching
    one on, because shell mode checks only the first word.
    """
    # `2>&1` is a no-op here - stderr is already merged into stdout - and
    # models reach for it constantly. Strip it rather than burn a turn.
    raw = command.replace("2>&1", "").strip()
    try:
        tokens = shlex.split(raw, posix=False)
    except ValueError as e:
        raise ValueError(f"Could not read that command: {e}") from e
    if not tokens:
        raise ValueError("No command was given.")
    first = tokens[0]
    exe = Path(first.strip("\"'")).name.lower()
    exe = exe[:-4] if exe.endswith(".exe") else exe
    use_shell = shell or exe in SHELL_ONLY
    if use_shell and exe in ALIASES:
        raw = ALIASES[exe] + raw[len(first):]
        exe = ALIASES[exe]
    if exe not in allowlist:
        raise ValueError(f"'{exe}' is not an allowed command. Allowed: "
                         f"{', '.join(sorted(allowlist))}.")
    if use_shell:
        if shutil.which(exe) is None and exe not in SHELL_ONLY:
            raise ValueError(f"'{exe}' is not installed on this computer.")
        return Prepared(raw, exe, True, [])
    if any(m in _unquoted(raw) for m in SHELL_SYNTAX):
        raise ValueError("Pipes and redirection need shell: true. Either add "
                         "shell: true to this call, or run the bare command "
                         "on its own.")
    # posix=False keeps the quotes, which exec would pass on as part of the
    # argument: `-c "print(42)"` would hand Python a string literal and print
    # nothing. Only a token wholly wrapped in one kind of quote is unwrapped.
    argv = [t[1:-1] if _quoted(t) else t for t in tokens]
    if shutil.which(argv[0]) is None:
        raise ValueError(f"'{exe}' is not installed on this computer.")
    return Prepared(raw, exe, False, argv)


class RunCommand:
    spec = ToolSpec(
        name="run_command",
        description=("Run a command in the workspace and return its output. "
                     "Use this to install packages, run tests, and build code. "
                     "Pipes and redirection need shell: true."),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string",
                            "description": "The command, e.g. 'python -m pytest -q'."},
                "timeout": {"type": "integer",
                            "description": "Seconds to allow. Default 120, max 900."},
                "shell": {"type": "boolean",
                          "description": "Run through the shell. Needed for "
                                         "pipes, &&, and redirection. Default false."},
            },
            "required": ["command"],
        },
    )

    def __init__(self, allowlist: set[str] | None = None,
                 default_timeout: float = 120.0, shell: bool = False):
        self.allowlist = allowlist or set(DEFAULT_ALLOWLIST)
        self.default_timeout = default_timeout
        self.shell = shell

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            prep = prepare(str(args.get("command", "")), self.allowlist,
                           shell=bool(args.get("shell")) or self.shell)
        except ValueError as e:
            return ToolResult(False, error=str(e))
        raw, argv, use_shell = prep.raw, prep.argv, prep.use_shell

        timeout = min(float(args.get("timeout") or self.default_timeout), 900.0)
        ctx.workspace.mkdir(parents=True, exist_ok=True)
        await ctx.event("command", {"argv": argv or [raw], "state": "start",
                                    "shell": use_shell})

        try:
            if use_shell:
                proc = await asyncio.create_subprocess_shell(
                    raw, cwd=str(ctx.workspace),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
            else:
                proc = await asyncio.create_subprocess_exec(
                    *argv, cwd=str(ctx.workspace),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
        except (OSError, ValueError) as e:
            return ToolResult(False, error=f"Could not start the command: {e}")

        try:
            raw_out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            timed_out = False
        except asyncio.TimeoutError:
            proc.kill()
            raw_out, _ = await proc.communicate()
            timed_out = True

        text = (raw_out or b"").decode("utf-8", errors="replace")
        truncated = len(text) > MAX_OUTPUT
        if truncated:
            head, tail = MAX_OUTPUT // 2, MAX_OUTPUT // 2 - 200
            text = (f"{text[:head]}\n\n... [output truncated] ...\n\n{text[-tail:]}")

        code = proc.returncode
        await ctx.event("command", {"argv": argv or [raw], "state": "done",
                                    "returncode": code, "timed_out": timed_out})

        if timed_out:
            return ToolResult(False, output=text, data={"timed_out": True},
                              error=(f"'{raw}' was still running after {timeout:.0f} "
                                     f"seconds and was stopped. Output so far is above."))
        if code != 0:
            return ToolResult(False, output=text,
                              data={"returncode": code},
                              error=f"'{raw}' failed with exit code {code}.")
        return ToolResult(True, output=text or "(no output)",
                          data={"returncode": 0, "truncated": truncated})