"""Kimi as an engine, driven headlessly through the kimi-code CLI.

Same arrangement as Claude Code: the CLI is already installed and signed in, so
turns run on the subscription that is already paid for and no key is stored
here. The model list is read from kimi's own config.toml rather than hardcoded,
so adding a provider there makes it appear in the dropdown without a change to
this file.

One difference worth knowing about, because it shows: kimi's prompt mode does
not stream. It returns the finished message in a single frame, so a Kimi turn
sits silent and then arrives all at once, where a local or Claude turn types
itself out. That is the CLI's behaviour, not something worth faking.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from forge import ledger

PREFIX = "kimi:"
CONFIG = Path.home() / ".kimi-code" / "config.toml"
BUNDLED = Path.home() / ".kimi-code" / "bin"

# Used only if config.toml cannot be read.
FALLBACK = ["kimi-code/kimi-for-coding", "kimi-code/k3"]

PRETTY = {
    "kimi-for-coding": "Kimi for Coding",
    "kimi-for-coding-highspeed": "Kimi Coding (fast)",
    "k3": "Kimi K3",
    "k3-256k": "Kimi K3 256k",
}


def is_kimi(model: str) -> bool:
    return str(model or "").startswith(PREFIX)


def alias(model: str) -> str:
    return str(model or "")[len(PREFIX):]


def _executable() -> str | None:
    found = shutil.which("kimi.exe" if sys.platform == "win32" else "kimi")
    if found:
        return found
    local = BUNDLED / ("kimi.exe" if sys.platform == "win32" else "kimi")
    return str(local) if local.exists() else None


def available() -> bool:
    return _executable() is not None


def _label(model_alias: str) -> str:
    tail = model_alias.split("/")[-1]
    return PRETTY.get(tail, tail.replace("-", " ").title())


def catalogue() -> list[dict]:
    """Model aliases, read from kimi's own configuration."""
    names: list[str] = []
    try:
        data = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
        names = list((data.get("models") or {}).keys())
        default = data.get("default_model")
        if default in names:                # the configured default leads
            names.remove(default)
            names.insert(0, default)
    except Exception:                                           # noqa: BLE001
        names = FALLBACK
    return [{"name": f"{PREFIX}{n}", "label": _label(n), "engine": "kimi"}
            for n in names if n]


@dataclass
class KimiResult:
    text: str = ""
    session_id: str = ""
    error: str = ""
    tools: list[dict] = field(default_factory=list)


async def send(
    prompt: str,
    *,
    model: str = "",
    session_id: str = "",
    cwd: Path | None = None,
    timeout: float = 900.0,
    on_text: Callable[[str], None] | None = None,
) -> KimiResult:
    """One turn. Continues an earlier one when given its session id."""
    exe = _executable()
    if exe is None:
        return KimiResult(error="Kimi Code is not installed on this machine.")

    argv = [exe, "-p", prompt, "--output-format", "stream-json"]
    name = alias(model)
    if name:
        argv += ["-m", name]
    if session_id:
        argv += ["-r", session_id]

    result = KimiResult()
    # Claude and Kimi keep their own transcripts server-side, so the context
    # strategy here is the engine's, not ours.
    call = ledger.Call(engine="kimi", model=alias(model) or None,
                       context_strategy="engine_session")
    user_on_text = on_text

    def on_text(chunk: str) -> None:                            # noqa: F811
        call.first_token()
        if user_on_text:
            user_on_text(chunk)

    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=str(cwd) if cwd else None,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    except Exception as e:                                      # noqa: BLE001
        failed = KimiResult(error=f"Could not start Kimi: {e}")
        call.close(done_reason="error", error=failed.error)
        return failed

    async def pump() -> None:
        assert proc.stdout is not None
        async for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            _absorb(event, result, on_text)

    try:
        await asyncio.wait_for(pump(), timeout=timeout)
        await proc.wait()
    except asyncio.CancelledError:
        proc.kill()
        call.close(done_reason="cancelled", error="cancelled")
        raise
    except asyncio.TimeoutError:
        proc.kill()
        result.error = result.error or f"Kimi did not answer within {timeout:.0f}s."
    except Exception as e:                                      # noqa: BLE001
        result.error = result.error or str(e)

    if not result.text and not result.error:
        stderr = b""
        if proc.stderr is not None:
            try:
                stderr = await proc.stderr.read()
            except Exception:                                   # noqa: BLE001
                pass
        detail = stderr.decode("utf-8", "replace").strip().splitlines()
        result.error = detail[-1] if detail else "Kimi returned nothing."
    # Kimi's CLI reports neither tokens nor cost. NULL means unknown; a zero
    # here would read as free and flatter every report it touched.
    call.close(done_reason="error" if result.error else "stop",
               error=result.error)
    return result


def _absorb(event: dict, result: KimiResult, on_text: Callable[[str], None] | None) -> None:
    role = event.get("role")

    if role == "assistant":
        chunk = event.get("content")
        if isinstance(chunk, str) and chunk:
            result.text += chunk
            if on_text:
                on_text(chunk)
        return

    if role == "tool":
        result.tools.append({"tool": str(event.get("name") or "?"),
                             "ok": not event.get("error"),
                             "error": str(event.get("error") or "")})
        return

    if role == "meta" and event.get("type") == "session.resume_hint":
        result.session_id = str(event.get("session_id") or "")
        return

    if role == "error" or event.get("type") == "error":
        result.error = str(event.get("content") or event.get("message")
                           or "Kimi reported an error.")
