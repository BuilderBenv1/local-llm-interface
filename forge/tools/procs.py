"""Background process management.

ProcessStart launches a subprocess under the same rules as run_command (an
allowlisted program, exec unless a shell is asked for or needed), keeps the
handle in a module-level dict keyed by name, and returns the first ~40 lines
of output after a short wait so an immediate crash is visible.

ProcessOutput reads whatever the process has produced since last read.

ProcessStop terminates it, and reap() terminates whatever a run left behind
when the run ends.
"""
from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forge.tools.base import ToolContext, ToolResult, ToolSpec, safe_path
from forge.tools.shell import ALIASES, DEFAULT_ALLOWLIST, SHELL_ONLY


# Shell syntax. Outside quotes, any of these means the command needs a shell.
_SHELL_SYNTAX = ("&&", "||", "|", ">", "<", ";", "`", "$(")


def _quoted(token: str) -> bool:
    return len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"


# Module-level dict to track running processes by name
_running_procs: dict[str, asyncio.subprocess.Process] = {}

# The run that started each process. The dict above is shared by every run in
# the server, so reaping at the end of one run must not touch another run's
# processes.
_owners: dict[str, str] = {}


def _spawn_kwargs() -> dict[str, Any]:
    """On POSIX the shell gets its own session, so the whole group it starts
    can be signalled at once. Windows needs no flag because taskkill walks the
    tree by parent id."""
    return {} if os.name == "nt" else {"start_new_session": True}


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    """Kill the process and everything it started.

    Under a shell, proc is the shell and the real work is its child; a dev
    server such as `npm run dev` starts children of its own even under exec.
    Killing only proc leaves those running: a stopped `python -m http.server`
    under a shell keeps serving, and because it still holds the stdout pipe,
    proc.wait() never returns. Hence the tree kill, and the
    bounded wait so a stubborn child cannot hang the caller.
    """
    if proc.returncode is None:
        if os.name == "nt":
            await asyncio.to_thread(
                subprocess.run, ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except asyncio.TimeoutError:
        pass


async def reap(run_id: str | None = None) -> list[str]:
    """Terminate every process the run started, or every process at all when
    run_id is None. Called from the runner's teardown so a run that ends or is
    stopped does not leave a server behind. Returns the names it stopped."""
    names = [n for n in list(_running_procs)
             if run_id is None or _owners.get(n) == run_id]
    for name in names:
        proc = _running_procs.pop(name, None)
        _owners.pop(name, None)
        if proc is not None:
            await _terminate(proc)
    return names


@dataclass
class ProcessStart:
    spec = ToolSpec(
        name="process_start",
        description=(
            "Launch a background process in the workspace. "
            "Keeps the handle in a module-level dict keyed by name. "
            "Returns the first ~40 lines of output after a short wait."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name for this process."},
                "command": {"type": "string", "description": "Command to run."},
                "cwd": {"type": "string", "description": (
                    "Folder inside the workspace to run in (optional; "
                    "defaults to the workspace).")},
                "shell": {"type": "boolean",
                          "description": "Run through the shell. Needed for "
                                         "pipes, &&, and redirection. Default false."},
            },
            "required": ["name", "command"],
        },
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args.get("name", ""))
        command = str(args.get("command", "")).strip()
        raw_cwd = str(args.get("cwd") or ".")

        if not name:
            return ToolResult(False, error="No process name was given.")
        if not command:
            return ToolResult(False, error="No command was given.")

        # The working folder goes through safe_path like every other tool's
        # path, so a process cannot be started from outside the workspace.
        try:
            cwd = safe_path(ctx.workspace, raw_cwd)
        except ValueError as e:
            return ToolResult(False, error=str(e))
        if not cwd.is_dir():
            return ToolResult(False, error=f"'{raw_cwd}' is not a folder in the "
                                           f"workspace.")

        # Check if already running
        if name in _running_procs:
            return ToolResult(False, error=(
                f"Process '{name}' is already running. Use process_stop first."))

        # The same leash as run_command: the program must be on its allowlist,
        # and a shell is used only when the call asks for one or the program
        # is a shell builtin. Unlike run_command, shell syntax in the command
        # does not switch a shell on by itself. In shell mode only the first
        # word is checked, so letting a stray `&` choose the shell would let
        # anything after it run unchecked.
        # `2>&1` is a no-op, since stderr is already merged, and models add it
        # constantly; run_command strips it for the same reason.
        raw = command.replace("2>&1", "").strip()
        try:
            tokens = shlex.split(raw, posix=False)
        except ValueError as e:
            return ToolResult(False, error=f"Could not read that command: {e}")
        if not tokens:
            return ToolResult(False, error="No command was given.")
        first = tokens[0]
        exe = Path(first.strip("\"'")).name.lower()
        exe = exe[:-4] if exe.endswith(".exe") else exe
        use_shell = bool(args.get("shell")) or exe in SHELL_ONLY
        if use_shell and exe in ALIASES:
            raw = ALIASES[exe] + raw[len(first):]
            exe = ALIASES[exe]
        if exe not in DEFAULT_ALLOWLIST:
            return ToolResult(False, error=(
                f"'{exe}' is not an allowed command. Allowed: "
                f"{', '.join(sorted(DEFAULT_ALLOWLIST))}."))
        argv: list[str] = []
        if use_shell:
            if shutil.which(exe) is None and exe not in SHELL_ONLY:
                return ToolResult(False, error=(
                    f"'{exe}' is not installed on this computer."))
        else:
            # A quoted argument reaches the program whole, so only bare
            # tokens can be shell syntax.
            if any(not _quoted(t) and any(m in t for m in _SHELL_SYNTAX)
                   for t in tokens):
                return ToolResult(False, error=(
                    "Pipes and redirection need shell: true. Either add "
                    "shell: true to this call, or run the bare command "
                    "on its own."))
            # posix=False keeps the quotes, which exec would pass on as part
            # of the argument: `-c "print(1)"` would hand Python a string
            # literal and print nothing.
            argv = [t[1:-1] if _quoted(t) else t for t in tokens]
            if shutil.which(argv[0]) is None:
                return ToolResult(False, error=(
                    f"'{exe}' is not installed on this computer."))

        try:
            if use_shell:
                proc = await asyncio.create_subprocess_shell(
                    raw, cwd=str(cwd),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    **_spawn_kwargs(),
                )
            else:
                proc = await asyncio.create_subprocess_exec(
                    *argv, cwd=str(cwd),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    **_spawn_kwargs(),
                )
        except (OSError, ValueError) as e:
            return ToolResult(False, error=f"Could not start the process: {e}")

        _running_procs[name] = proc
        _owners[name] = ctx.run_id

        # Wait a short time for initial output. The first readline must be kept,
        # not just awaited - discarding it swallows the line the caller wanted.
        initial_output = b""
        try:
            initial_output += await asyncio.wait_for(proc.stdout.readline(),
                                                     timeout=0.5)
        except asyncio.TimeoutError:
            pass

        # Read up to ~40 lines of initial output
        try:
            while True:
                line = await asyncio.wait_for(proc.stdout.readline(), timeout=0.1)
                if not line:
                    break
                initial_output += line
                if initial_output.count(b"\n") >= 40:
                    break
        except asyncio.TimeoutError:
            pass

        text = initial_output.decode("utf-8", errors="replace").rstrip()
        return ToolResult(True, output=text or "(no output yet)",
                          data={"name": name, "shell": use_shell})


@dataclass
class ProcessOutput:
    spec = ToolSpec(
        name="process_output",
        description=(
            "Read output from a running process since the last read. "
            "Use this to stream output from background processes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the process."},
                "lines": {
                    "type": "integer",
                    "description": "Number of lines to read (optional).",
                },
            },
            "required": ["name"],
        },
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args.get("name", ""))
        limit_lines = int(args.get("lines") or 100)

        if not name:
            return ToolResult(False, error="No process name was given.")
        if name not in _running_procs:
            return ToolResult(False, error=(
                f"Process '{name}' is not running. Use process_start first."))

        proc = _running_procs[name]

        output = b""
        try:
            while True:
                line = await asyncio.wait_for(proc.stdout.readline(), timeout=0.1)
                if not line:
                    break
                output += line
                if output.count(b"\n") >= limit_lines:
                    break
        except asyncio.TimeoutError:
            pass

        text = output.decode("utf-8", errors="replace").rstrip()
        return ToolResult(True, output=text or "(no new output)", data={"name": name})


@dataclass
class ProcessStop:
    spec = ToolSpec(
        name="process_stop",
        description=(
            "Terminate a running process. Use this to stop background processes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the process."},
            },
            "required": ["name"],
        },
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args.get("name", ""))

        if not name:
            return ToolResult(False, error="No process name was given.")
        if name not in _running_procs:
            return ToolResult(False, error=(
                f"Process '{name}' is not running. Use process_start first."))

        proc = _running_procs.pop(name)
        _owners.pop(name, None)
        await _terminate(proc)
        return ToolResult(True, output=f"Process '{name}' has been stopped.", data={"name": name})


def build(workspace: Path) -> list[ProcessStart | ProcessOutput | ProcessStop]:
    """Build the process tools for registration."""
    return [
        ProcessStart(),
        ProcessOutput(),
        ProcessStop(),
    ]
