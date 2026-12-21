"""Running commands, on a leash.

By default the command is an argument list, the executable must be on an
allowlist, the working directory is the workspace, output is capped and there
is always a timeout. An agent that can run arbitrary shell is an agent that can
do arbitrary damage, and small models are exactly the ones you should not trust
with that.

Two escapes exist, and both keep the jail, the timeout and the output cap:

  * `shell: true` as a tool argument - per call, chosen by the model, for pipes
    and redirection.
  * a command that only exists as a shell builtin. `dir`, `cat`, `pwd` are not
    executables on Windows, so resolving them as one fails; they switch the
    call to shell mode automatically rather than burning a turn on the refusal.
"""
from __future__ import annotations

import asyncio
import shlex
import shutil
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
        raw = str(args.get("command", "")).strip()
        if not raw:
            return ToolResult(False, error="No command was given.")

        # `2>&1` is a no-op here - stderr is already merged into stdout - and
        # models reach for it constantly. Strip it rather than burn a turn.
        raw = raw.replace("2>&1", "").strip()

        first = raw.split()[0].strip("\"'") if raw.split() else ""
        exe = Path(first).name.lower()
        exe = exe[:-4] if exe.endswith(".exe") else exe
        use_shell = bool(args.get("shell")) or self.shell or exe in SHELL_ONLY or any(ch in raw for ch in "|>;<&;")

        if use_shell:
            if exe in ALIASES:
                raw = ALIASES[exe] + raw[len(first):]
                exe = ALIASES[exe]
            if exe not in self.allowlist:
                return ToolResult(False, error=(
                    f"'{exe}' is not an allowed command. Allowed: "
                    f"{', '.join(sorted(self.allowlist))}."))
            argv: list[str] = []
        else:
            try:
                argv = shlex.split(raw, posix=False)
            except ValueError as e:
                return ToolResult(False, error=f"Could not read that command: {e}")
            if not argv:
                return ToolResult(False, error="No command was given.")
            for token in argv:
                if any(ch in token for ch in ("&&", "||", "|", ">", "<", ";",
                                              "`", "$(")):
                    return ToolResult(False, error=(
                        "Pipes and redirection need shell: true. Either add "
                        "shell: true to this call, or run the bare command "
                        "on its own."))
            if exe not in self.allowlist:
                return ToolResult(False, error=(
                    f"'{exe}' is not an allowed command. Allowed: "
                    f"{', '.join(sorted(self.allowlist))}."))
            if shutil.which(argv[0].strip('"')) is None:
                return ToolResult(False, error=(
                    f"'{exe}' is not installed on this computer."))

        if use_shell and shutil.which(exe) is None and exe not in SHELL_ONLY:
            return ToolResult(False, error=(
                f"'{exe}' is not installed on this computer."))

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