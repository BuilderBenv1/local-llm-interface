"""Installing and removing local models, by driving the Ollama CLI.

Pulling is done through the CLI rather than the HTTP API because it is the
CLI that knows how to resolve an hf.co/<repo>:<quant> name into the right
file, and because its progress output is already the thing worth showing.
"""
from __future__ import annotations

import asyncio
import re
import shutil
import sys
from dataclasses import dataclass
from typing import Awaitable, Callable

# "pulling 8eeb52dfa2b1: 42% ▕███ ▏ 2.1 GB/5.0 GB 12 MB/s 4m2s"
PERCENT = re.compile(r"(\d{1,3})\s*%")
NAME = re.compile(r"^[a-zA-Z0-9][\w.\-/]*(:[\w.\-]+)?$")


def _ollama() -> str | None:
    return shutil.which("ollama.exe" if sys.platform == "win32" else "ollama") \
        or shutil.which("ollama")


def available() -> bool:
    return _ollama() is not None


def is_safe(name: str) -> bool:
    """A model name reaches this from a web page, so it is checked, not trusted."""
    return bool(name) and len(name) < 200 and bool(NAME.match(name))


@dataclass
class Outcome:
    ok: bool
    message: str = ""


async def pull(name: str, on_progress: Callable[[dict], Awaitable[None]] | None = None,
               timeout: float = 7200.0) -> Outcome:
    """Download a model. Long-running: a big quant is tens of gigabytes."""
    exe = _ollama()
    if exe is None:
        return Outcome(False, "Ollama is not installed.")
    if not is_safe(name):
        return Outcome(False, f"'{name}' is not a valid model name.")

    proc = await asyncio.create_subprocess_exec(
        exe, "pull", name,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)

    last = -1

    async def watch() -> None:
        nonlocal last
        assert proc.stdout is not None
        # Progress is redrawn on one line with carriage returns, so this reads
        # by separator rather than by line or it would block until the end.
        while True:
            chunk = await proc.stdout.read(256)
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            hit = PERCENT.findall(text)
            if not hit or not on_progress:
                continue
            percent = int(hit[-1])
            if percent != last:
                last = percent
                await on_progress({"percent": percent})

    try:
        await asyncio.wait_for(watch(), timeout=timeout)
        code = await proc.wait()
    except asyncio.TimeoutError:
        proc.kill()
        return Outcome(False, "The download took too long and was stopped.")
    except Exception as e:                                      # noqa: BLE001
        return Outcome(False, str(e))

    if code != 0:
        return Outcome(False, f"Ollama could not pull '{name}'.")
    return Outcome(True, f"Installed {name}.")


async def remove(name: str) -> Outcome:
    exe = _ollama()
    if exe is None:
        return Outcome(False, "Ollama is not installed.")
    if not is_safe(name):
        return Outcome(False, f"'{name}' is not a valid model name.")

    proc = await asyncio.create_subprocess_exec(
        exe, "rm", name,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    if proc.returncode != 0:
        detail = out.decode("utf-8", "replace").strip().splitlines()
        return Outcome(False, detail[-1] if detail else f"Could not remove '{name}'.")
    return Outcome(True, f"Removed {name}.")
