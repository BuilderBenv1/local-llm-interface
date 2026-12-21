"""Background process management.

ProcessStart launches a subprocess via asyncio.create_subprocess_shell, keeps
the handle in a module-level dict keyed by name, and returns the first ~40
lines of output after a short wait so an immediate crash is visible.

ProcessOutput reads whatever the process has produced since last read.

ProcessStop terminates it.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forge.tools.base import ToolContext, ToolResult, ToolSpec


# Module-level dict to track running processes by name
_running_procs: dict[str, asyncio.subprocess.Process] = {}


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
                "cwd": {"type": "string", "description": "Working directory (optional)."},
            },
            "required": ["name", "command"],
        },
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args.get("name", ""))
        command = str(args.get("command", "")).strip()
        cwd_str = str(args.get("cwd") or ctx.workspace)

        if not name:
            return ToolResult(False, error="No process name was given.")
        if not command:
            return ToolResult(False, error="No command was given.")

        # Check if already running
        if name in _running_procs:
            return ToolResult(False, error=(
                f"Process '{name}' is already running. Use process_stop first."))

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=cwd_str,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except (OSError, ValueError) as e:
            return ToolResult(False, error=f"Could not start the process: {e}")

        _running_procs[name] = proc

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
        return ToolResult(True, output=text or "(no output yet)", data={"name": name})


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

        proc = _running_procs[name]
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass

        del _running_procs[name]
        return ToolResult(True, output=f"Process '{name}' has been stopped.", data={"name": name})


def build(workspace: Path) -> list[ProcessStart | ProcessOutput | ProcessStop]:
    """Build the process tools for registration."""
    return [
        ProcessStart(),
        ProcessOutput(),
        ProcessStop(),
    ]
