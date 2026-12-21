"""Ollama transport and the generation guard.

This module is the only thing in Forge that talks to the model. It carries
the protocol invariants that stop the two silent failure modes of local models:

  * an oversized prompt being quietly truncated to half the context window
  * a long answer being cut off mid-sentence with no error anywhere

Both are real, both were measured against Ollama 0.32.15, and neither produces
an exception on its own. See docs/superpowers/specs for the full write-up.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

DEFAULT_HOST = "http://127.0.0.1:11434"

CONTINUE_HINT = (
    "Continue from exactly where you stopped. Do not repeat any text you have "
    "already written. Do not restate the task, apologise, or add a preamble. "
    "Resume mid-sentence if that is where you stopped."
)

# Ollama's phrasing when prompt plus output will not fit. The window can be
# widened to the model's real maximum, which costs one reload and saves the
# node; continuing without widening cannot help.
CONTEXT_WALL = "exceeds the available context"


@dataclass
class Completion:
    text: str = ""
    thinking: str = ""
    done_reason: str = "stop"
    prompt_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[dict] = field(default_factory=list)  # native tool calls from the model
    model: str = ""
    continuations: int = 0
    truncated: bool = False          # ran out of continuation attempts
    context_wall: bool = False       # stopped against the window, not our cap
    widened: int = 0                 # window was raised to this after a wall

    def hit_token_cap(self, num_predict: int | None) -> bool:
        """`done_reason == "length"` is overloaded: it means either we reached
        the caller's token cap, or the prompt plus output filled the context
        window. Only the first is safely continuable - continuing the second
        loops forever."""
        if self.done_reason != "length" or not num_predict or num_predict <= 0:
            return False
        return self.output_tokens >= num_predict


class ModelUnavailable(Exception):
    """The engine is not running, or the model is not installed."""


class OllamaError(Exception):
    def __init__(self, status: int, kind: str, message: str, detail: dict):
        super().__init__(message)
        self.status, self.kind, self.detail = status, kind, detail

    @property
    def is_context_wall(self) -> bool:
        return CONTEXT_WALL in str(self).lower()


@dataclass
class ModelInfo:
    name: str
    family: str = ""
    max_context: int = 4096
    capabilities: set[str] = field(default_factory=set)

    @property
    def can_think(self) -> bool:
        return "thinking" in self.capabilities


class Engine:
    """A small, opinionated Ollama client."""

    def __init__(self, host: str = DEFAULT_HOST, timeout: float = 600.0):
        self.host = host.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self.host, timeout=timeout)
        self._info: dict[str, ModelInfo] = {}
        self._pinned_ctx: dict[str, int] = {}

    async def aclose(self) -> None:
        await self._client.aclose()

    # ---------------------------------------------------------------- info --
    async def available(self) -> bool:
        try:
            r = await self._client.get("/api/version", timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    async def installed_models(self) -> list[str]:
        try:
            r = await self._client.get("/api/tags", timeout=15.0)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except Exception as exc:
            raise ModelUnavailable("The assistant engine is not running.") from exc

    async def info(self, model: str) -> ModelInfo:
        """Capabilities come from /api/show only. /api/tags under-reports them:
        it omits `tools` and `thinking` for several models."""
        if model in self._info:
            return self._info[model]
        r = await self._client.post("/api/show", json={"model": model}, timeout=30.0)
        if r.status_code == 404:
            raise ModelUnavailable(f"The language model '{model}' is not installed.")
        r.raise_for_status()
        raw = r.json()
        raw.pop("tensors", None)          # ~40KB returned unconditionally
        minfo = raw.get("model_info") or {}
        arch = minfo.get("general.architecture", "")
        info = ModelInfo(
            name=model,
            family=arch,
            max_context=int(minfo.get(f"{arch}.context_length", 4096) or 4096),
            capabilities=set(raw.get("capabilities") or []),
        )
        self._info[model] = info
        return info

    def context_for(self, model: str, wanted: int) -> int:
        """num_ctx is a load-time option: changing it reloads the model, which
        costs seconds. Pin one value per model for the process lifetime and
        never lower it."""
        info = self._info.get(model)
        value = min(wanted, info.max_context) if info else wanted
        value = max(value, self._pinned_ctx.get(model, 0))
        self._pinned_ctx[model] = value
        return value

    def widen(self, model: str) -> int:
        """Raise the pinned window to the model's real maximum.

        Called only after a context-wall error, so the reload cost is paid once
        per model rather than being charged to every call up front.
        """
        info = self._info.get(model)
        if info is None:
            return self._pinned_ctx.get(model, 0)
        self._pinned_ctx[model] = max(info.max_context, self._pinned_ctx.get(model, 0))
        return self._pinned_ctx[model]

    # ---------------------------------------------------------------- chat --
    async def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        num_ctx: int = 16384,
        num_predict: int = 2048,
        temperature: float = 0.3,
        top_p: float = 0.9,
        think: bool | str = False,
        stop: list[str] | None = None,
        on_text: Callable[[str], None] | None = None,
        tools: list[dict] | None = None,
        max_continuations: int = 6,
    ) -> Completion:
        """Generate, and keep going if the answer is cut short."""
        info = await self.info(model)
        ctx = self.context_for(model, num_ctx)
        predict = max(1, num_predict)              # 0 means "unset" to Ollama
        want_think = think if (think and info.can_think) else False

        try:
            first = await self._once(model, messages, ctx, predict, temperature,
                                     top_p, want_think, stop, on_text, tools)
        except OllamaError as e:
            if not e.is_context_wall:
                raise
            # The prompt does not fit. Widen to the model's maximum and try
            # once more rather than failing a node we could still run.
            widened = self.widen(model)
            if widened <= ctx:
                raise
            ctx = widened
            first = await self._once(model, messages, ctx, predict, temperature,
                                     top_p, want_think, stop, on_text, tools)
            first.widened = widened

        return await self._continue(model, messages, first, ctx, predict,
                                    temperature, top_p, stop, on_text,
                                    max_continuations)

    async def _once(self, model, messages, ctx, predict, temperature, top_p,
                    think, stop, on_text,
                    tools: list[dict] | None = None) -> Completion:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            # Without these two, Ollama silently discards half the prompt and
            # slides the window mid-generation. Neither is documented.
            "truncate": False,
            "shift": False,
            "think": think,
            "keep_alive": "30m",
            "options": {
                "num_ctx": ctx,
                "num_predict": predict,
                "temperature": temperature,
                "top_p": top_p,
            },
        }
        if tools:
            body["tools"] = tools
        if stop:
            body["options"]["stop"] = stop

        out = Completion(model=model)
        async with self._client.stream("POST", "/api/chat", json=body) as r:
            if r.status_code >= 400:
                await r.aread()
                self._raise(r)
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message") or {}
                if t := msg.get("thinking"):
                    out.thinking += t
                if c := msg.get("content"):
                    out.text += c
                    if on_text:
                        on_text(c)
                for call in msg.get("tool_calls") or ():
                    fn = call.get("function") or {}
                    called = fn.get("name")
                    if not called:
                        continue
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args or "{}")
                        except ValueError:
                            raw_args = {}
                    out.tool_calls.append({"name": called,
                                           "args": raw_args or {}})
                if chunk.get("done"):
                    out.done_reason = chunk.get("done_reason", "stop")
                    out.prompt_tokens = chunk.get("prompt_eval_count", 0)
                    out.output_tokens = chunk.get("eval_count", 0)
        return out

    @staticmethod
    def stitch(accumulated: str, new: str) -> str:
        """Join a continuation onto what we already have.

        This must NOT be a plain concatenation. Whether Ollama echoes the
        prefill back is template-dependent, and was verified by experiment:
        llama3.1 (Go template) returns only the continuation, while the qwen3
        family (Jinja template) repeats the entire prefill first. Concatenating
        blindly duplicates the whole document on every round, and the result
        still looks well-formed, so nothing errors - you just get garbage.
        """
        if not accumulated:
            return new
        if new.startswith(accumulated):                     # full echo
            return new
        for n in range(min(len(accumulated), len(new)), 0, -1):
            if new.startswith(accumulated[-n:]):            # partial overlap
                return accumulated + new[n:]
        return accumulated + new                            # no echo

    async def _continue(self, model, messages, resp, ctx, predict, temperature,
                        top_p, stop, on_text, max_continuations) -> Completion:
        accumulated = resp.text
        rounds = 0
        while resp.done_reason == "length":
            if not resp.hit_token_cap(predict):
                # Stopped against the context window. Continuing cannot help.
                resp.text, resp.context_wall = accumulated, True
                return resp
            if rounds >= max_continuations:
                resp.text, resp.truncated = accumulated, True
                resp.continuations = rounds
                return resp
            rounds += 1
            resp = await self._once(
                model,
                [*messages,
                 {"role": "user", "content": CONTINUE_HINT},
                 {"role": "assistant", "content": accumulated}],
                ctx, predict, temperature, top_p,
                False,          # a truthy think discards the prefill position
                stop, on_text,
            )
            accumulated = self.stitch(accumulated, resp.text)
        resp.text = accumulated
        resp.continuations = rounds
        return resp

    @staticmethod
    def _raise(r: httpx.Response) -> None:
        try:
            body = r.json()
        except Exception:
            raise OllamaError(r.status_code, "http", r.text, {})
        raw = body.get("error", "")
        # Structured errors arrive as a JSON *string* nested inside `error`.
        if isinstance(raw, str) and raw.lstrip().startswith("{"):
            try:
                inner = json.loads(raw).get("error", {})
                raise OllamaError(r.status_code, inner.get("type", "unknown"),
                                  inner.get("message", raw), inner)
            except json.JSONDecodeError:
                pass
        raise OllamaError(r.status_code, "unknown", str(raw), body)


def estimate_tokens(text: str) -> int:
    """Rough, deliberately conservative. Used only to decide how much document
    text fits in a prompt, where over-estimating is the safe direction."""
    return max(1, len(text) // 3)