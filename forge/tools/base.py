"""The tool surface.

Every capability an agent has is a Tool. Tools are deliberately few, narrowly
scoped, and always bounded: tool-selection accuracy on small local models falls
off sharply past roughly five choices, so a node is given only the tools its
workflow declares, never the whole catalogue.

A Tool never raises for an expected failure. It returns a ToolResult with
`ok=False` and a short, actionable message, because that message goes straight
back into the model's context and has to be something it can act on.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def for_model(self, cap: int = 6000) -> str:
        """What the model sees.

        A failure MUST carry its output as well as its error line. An earlier
        version returned only the error, so a model running a failing test
        command saw "exit code 4" and never the line underneath saying which
        file was missing. It spent eleven tool calls re-running the same
        command with different flags, flying blind. The output is the part it
        can actually act on.

        Truncation keeps head and tail: the useful parts of command output are
        almost always at the edges.
        """
        if self.ok:
            text = self.output
        elif self.output.strip():
            text = f"FAILED: {self.error}\n\n{self.output}"
        else:
            text = f"FAILED: {self.error}"
        if len(text) <= cap:
            return text
        head, tail = cap // 2, cap // 2 - 200
        return (f"{text[:head]}\n\n... [{len(text) - cap} characters omitted] ...\n\n"
                f"{text[-tail:]}")


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]      # JSON Schema for the arguments object

    def as_prompt_block(self) -> str:
        """Tools are described in plain text, not a JSON tool schema.

        Small local models emit fenced text far more reliably than they emit
        well-formed tool-call JSON, and a malformed text block is still
        readable enough to repair. See the protocol notes in the spec.
        """
        props = self.parameters.get("properties", {})
        required = set(self.parameters.get("required", []))
        lines = [f"### {self.name}", self.description, "Arguments:"]
        for key, meta in props.items():
            flag = "required" if key in required else "optional"
            desc = meta.get("description", "")
            lines.append(f"  - {key} ({meta.get('type', 'string')}, {flag}): {desc}")
        return "\n".join(lines)

    def to_native_schema(self) -> dict[str, Any]:
        """OpenAI-style tool schema for providers that support native tool
        calling (e.g. Ollama). The harness can hand this straight to the
        model instead of relying on the fenced text protocol."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class Tool(Protocol):
    spec: ToolSpec

    async def run(self, args: dict[str, Any], ctx: "ToolContext") -> ToolResult: ...


@dataclass
class ToolContext:
    """Everything a tool is allowed to touch. Passing this explicitly is what
    keeps a tool from reaching outside its run."""
    workspace: Path
    run_id: str
    emit: Callable[[str, dict], Awaitable[None]] | None = None
    settings: dict[str, Any] = field(default_factory=dict)

    async def event(self, kind: str, data: dict) -> None:
        if self.emit:
            await self.emit(kind, data)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.spec.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def subset(self, names: list[str]) -> list[Tool]:
        """A node gets only what it declared. Unknown names are ignored rather
        than fatal, so a workflow referencing an optional tool still runs."""
        return [self._tools[n] for n in names if n in self._tools]

    def names(self) -> list[str]:
        return sorted(self._tools)


def owned_by(owner: str, run_id: str) -> bool:
    """Whether a resource filed under owner belongs to run_id. A delegated
    child works under "<run>/child/<id>", so what it starts belongs to the
    run that spawned it and goes when that run is cleaned up."""
    return owner == run_id or owner.startswith(run_id + "/child/")


def safe_path(workspace: Path, candidate: str) -> Path:
    """Resolve a path and refuse anything outside the workspace.

    Checked after resolution, so `..` traversal and symlinks are both caught.
    """
    target = (workspace / candidate).resolve()
    root = workspace.resolve()
    if target != root and root not in target.parents:
        raise ValueError(
            f"'{candidate}' is outside the workspace. Paths must stay inside it."
        )
    return target


def parse_args(raw: str) -> dict[str, Any]:
    """Parse a tool-call argument block.

    Accepts strict JSON first, then falls back to `key: value` lines, which is
    what a small model produces when it drifts. Being lenient here converts a
    whole class of retries into successes.
    """
    raw = raw.strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
    args: dict[str, Any] = {}
    key, buf = None, []
    for line in raw.splitlines():
        if ":" in line and not line.startswith((" ", "\t")):
            head, _, rest = line.partition(":")
            candidate = head.strip()
            if candidate and " " not in candidate:
                if key is not None:
                    args[key] = "\n".join(buf).strip()
                key, buf = candidate, [rest.strip()]
                continue
        if key is not None:
            buf.append(line)
    if key is not None:
        args[key] = "\n".join(buf).strip()
    for k, v in list(args.items()):
        if isinstance(v, str):
            low = v.lower()
            if low in ("true", "false"):
                args[k] = low == "true"
            elif v.isdigit():
                args[k] = int(v)
            else:
                args[k] = _unescape_quotes(v)
    return args


def _unescape_quotes(value: str) -> str:
    r"""Undo JSON-style quote escaping in a plain text value.

    Models frequently start a tool call as JSON, abandon it, and fall back to
    `key: value` lines while still escaping quotes out of habit. That produced
    Python files full of \" instead of ", which do not parse.

    Only quotes are touched. Backslash sequences that matter in real code -
    \n, \t, \\, regex escapes - are left exactly as they are, because in this
    format a newline is already a real newline.
    """
    if '\\"' not in value and "\\'" not in value:
        return value
    return value.replace('\\"', '"').replace("\\'", "'")
