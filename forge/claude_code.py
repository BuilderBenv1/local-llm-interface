"""Claude Code as an engine, driven headlessly.

This is not an API client. It shells out to the `claude` CLI already installed
and signed in on this machine, so turns run on the subscription that is already
paid for and no API key is stored anywhere in this project.

The point of having it here is comparison: the same question, asked of a local
model and of Claude, inside one interface. Which engine answered a turn is
therefore never inferred - it is recorded on the message and shown.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from forge import ledger

PREFIX = "claude:"

# Aliases the CLI resolves to whatever the current model is, so this list does
# not go stale every time a new version ships.
MODELS = [
    ("sonnet", "Sonnet 5"),
    ("opus", "Opus 5"),
    ("fable", "Fable 5"),
    ("haiku", "Haiku 4.5"),
]


def is_claude(model: str) -> bool:
    return str(model or "").startswith(PREFIX)


def alias(model: str) -> str:
    return str(model or "")[len(PREFIX):] or "sonnet"


def catalogue() -> list[dict]:
    return [{"name": f"{PREFIX}{a}", "label": label, "engine": "claude"}
            for a, label in MODELS]


def _executable() -> str | None:
    """Windows installs the CLI as a .cmd shim, which cannot be exec'd directly."""
    return shutil.which("claude.cmd") if sys.platform == "win32" else shutil.which("claude")


def available() -> bool:
    return _executable() is not None


@dataclass
class ClaudeResult:
    text: str = ""
    session_id: str = ""
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0     # prompt prefix served from Claude's cache
    cache_write_tokens: int = 0    # prompt prefix written to it
    reported: bool = False         # the CLI sent its final usage report
    error: str = ""
    tools: list[dict] = field(default_factory=list)


async def send(
    prompt: str,
    *,
    model: str = "sonnet",
    session_id: str = "",
    cwd: Path | None = None,
    allow_tools: bool = False,
    timeout: float = 600.0,
    on_text: Callable[[str], None] | None = None,
) -> ClaudeResult:
    """One turn. Continues an earlier one when given its session id."""
    exe = _executable()
    if exe is None:
        return ClaudeResult(error="Claude Code is not installed on this machine.")

    argv = [exe, "-p", prompt, "--model", alias(model),
            "--output-format", "stream-json", "--include-partial-messages",
            "--verbose"]
    if session_id:
        argv += ["--resume", session_id]
    if not allow_tools:
        # A plain conversation should not be able to touch the disk.
        argv += ["--allowed-tools", ""]

    result = ClaudeResult()
    # Claude and Kimi keep their own transcripts server-side, so the context
    # strategy here is the engine's, not ours.
    call = ledger.Call(engine="claude", model=alias(model) or None,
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
        failed = ClaudeResult(error=f"Could not start Claude Code: {e}")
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
        result.error = result.error or f"Claude Code did not answer within {timeout:.0f}s."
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
        result.error = detail[-1] if detail else "Claude Code returned nothing."
    # Tokens are NULL unless the CLI reported them: a run that died before
    # its usage report did not use zero tokens, it used an unknown number.
    # input_tokens excludes cached prefix tokens, so without the two cache
    # columns a resumed session would look almost free to reprice.
    seen = result.reported
    call.close(input_tokens=result.input_tokens if seen else None,
               output_tokens=result.output_tokens if seen else None,
               cache_read_tokens=result.cache_read_tokens if seen else None,
               cache_write_tokens=result.cache_write_tokens if seen else None,
               # The CLI's figure: what this turn would cost on the API. On a
               # subscription it is not money spent, and reports say so.
               cost_usd=result.cost_usd if seen else None,
               done_reason="error" if result.error else "stop",
               error=result.error)
    return result


def _absorb(event: dict, result: ClaudeResult, on_text: Callable[[str], None] | None) -> None:
    kind = event.get("type")

    if kind == "stream_event":
        inner = event.get("event") or {}
        if inner.get("type") == "content_block_delta":
            delta = inner.get("delta") or {}
            if delta.get("type") == "text_delta":
                chunk = delta.get("text") or ""
                result.text += chunk
                if chunk and on_text:
                    on_text(chunk)
        return

    if kind == "assistant":
        # Tool use is reported so the transcript shows it, even though a plain
        # conversation runs with tools switched off.
        for block in (event.get("message") or {}).get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                result.tools.append({"tool": block.get("name", "?"), "ok": True, "error": ""})
        return

    if kind == "result":
        result.session_id = event.get("session_id") or result.session_id
        result.cost_usd = float(event.get("total_cost_usd") or 0.0)
        usage: dict[str, Any] = event.get("usage") or {}
        result.reported = bool(usage)
        result.input_tokens = int(usage.get("input_tokens") or 0)
        result.output_tokens = int(usage.get("output_tokens") or 0)
        result.cache_read_tokens = int(usage.get("cache_read_input_tokens") or 0)
        result.cache_write_tokens = int(usage.get("cache_creation_input_tokens") or 0)
        if event.get("is_error"):
            result.error = str(event.get("result") or "Claude Code reported an error.")
