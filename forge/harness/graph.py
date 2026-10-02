"""Workflows: what runs, in what order, with what wired to what.

A workflow is a DAG of typed nodes. Data moves along declared edges as named
channels, never as a shared conversation. That is the whole reason this scales
where a chat-based agent team does not: node 12's prompt is the same size as
node 2's, because it sees only what it declared it needs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

NodeKind = Literal["agent", "tool", "branch", "map", "human", "subflow"]

_TERMINAL = {"done", "failed", "skipped"}


class WorkflowError(Exception):
    """A workflow that cannot run. The message is shown to the author."""


@dataclass
class Node:
    id: str
    kind: NodeKind
    title: str = ""
    # agent nodes
    agent: str = ""                       # named agent definition
    model: str = ""                       # overrides the agent's model
    prompt: str = ""                      # task template, may use {{inputs}}
    tools: list[str] = field(default_factory=list)
    max_tool_calls: int = 8
    min_tool_calls: int = 0
    max_output_tokens: int = 2048
    complexity: Any = ""                  # routing hint: low|medium|high or 0..1;
                                          # overrides the agent's declared effort
    choices: list[str] = field(default_factory=list)   # a closed question's options;
                                          # makes the step classifier-eligible
    # tool nodes
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    # branch nodes
    when: str = ""                        # channel name to test
    cases: dict[str, str] = field(default_factory=dict)   # value -> node id
    # map nodes
    over: str = ""                        # channel holding a list
    body: list[str] = field(default_factory=list)         # node ids to run per item
    # wiring
    needs: list[str] = field(default_factory=list)
    inputs: dict[str, str] = field(default_factory=dict)  # local name -> "node.channel"
    output: str = "text"                  # channel name this node publishes
    # bookkeeping, set during a run
    status: str = "pending"
    error: str = ""

    @property
    def label(self) -> str:
        return self.title or self.id


@dataclass
class Workflow:
    name: str
    description: str = ""
    nodes: list[Node] = field(default_factory=list)
    inputs: dict[str, str] = field(default_factory=dict)   # name -> description
    triggers: list[dict] = field(default_factory=list)

    def get(self, node_id: str) -> Node | None:
        return next((n for n in self.nodes if n.id == node_id), None)

    def ready(self) -> list[Node]:
        """Nodes whose dependencies have all finished successfully."""
        out = []
        for n in self.nodes:
            if n.status != "pending":
                continue
            deps = [self.get(d) for d in n.needs]
            if any(d is None or d.status != "done" for d in deps):
                continue
            out.append(n)
        return out

    def blocked(self) -> list[Node]:
        return [n for n in self.nodes
                if n.status == "pending"
                and any((d := self.get(dep)) is not None and d.status in ("failed", "skipped")
                        for dep in n.needs)]

    def finished(self) -> bool:
        return all(n.status in _TERMINAL for n in self.nodes)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputs": self.inputs,
            "triggers": self.triggers,
            "nodes": [
                {k: v for k, v in vars(n).items()
                 if v not in ("", [], {}, None) or k in ("id", "kind")}
                for n in self.nodes
            ],
        }


def load(path: str | Path) -> Workflow:
    p = Path(path)
    if not p.exists():
        raise WorkflowError(f"No workflow file at {p}")
    raw = p.read_text(encoding="utf-8")
    try:
        data = json.loads(raw) if p.suffix == ".json" else _mini_yaml(raw)
    except Exception as e:
        raise WorkflowError(f"{p.name} could not be read: {e}") from e
    return from_dict(data)


def from_dict(data: dict) -> Workflow:
    if not isinstance(data, dict):
        raise WorkflowError("A workflow must be a mapping.")
    if "nodes" not in data:
        raise WorkflowError("A workflow needs a 'nodes' list.")

    known = {f for f in Node.__dataclass_fields__}
    nodes: list[Node] = []
    for i, raw in enumerate(data["nodes"]):
        if "id" not in raw:
            raise WorkflowError(f"Node {i + 1} has no 'id'.")
        if "kind" not in raw:
            raise WorkflowError(f"Node '{raw['id']}' has no 'kind'.")
        unknown = set(raw) - known
        if unknown:
            raise WorkflowError(
                f"Node '{raw['id']}' has unrecognised settings: "
                f"{', '.join(sorted(unknown))}")
        nodes.append(Node(**raw))

    wf = Workflow(
        name=data.get("name", "workflow"),
        description=data.get("description", ""),
        nodes=nodes,
        inputs=data.get("inputs", {}) or {},
        triggers=data.get("triggers", []) or [],
    )
    validate(wf)
    return wf


def validate(wf: Workflow) -> None:
    ids = [n.id for n in wf.nodes]
    if len(ids) != len(set(ids)):
        dupes = {i for i in ids if ids.count(i) > 1}
        raise WorkflowError(f"Duplicate node ids: {', '.join(sorted(dupes))}")
    if not wf.nodes:
        raise WorkflowError("A workflow needs at least one node.")

    for n in wf.nodes:
        for dep in n.needs:
            if dep not in ids:
                raise WorkflowError(f"Node '{n.id}' needs '{dep}', which does not exist.")
        for local, ref in n.inputs.items():
            source = ref.split(".")[0]
            if source not in ids and source != "run":
                raise WorkflowError(
                    f"Node '{n.id}' reads '{ref}', but '{source}' is not a node.")
            if source in ids and source not in n.needs:
                # A node that reads another node's output must wait for it.
                n.needs.append(source)
        if n.kind == "agent" and not n.prompt:
            raise WorkflowError(f"Agent node '{n.id}' has no prompt.")
        if n.kind == "tool" and not n.tool:
            raise WorkflowError(f"Tool node '{n.id}' does not say which tool to run.")
        if n.kind == "branch":
            if not n.when:
                raise WorkflowError(f"Branch node '{n.id}' has no 'when'.")
            for value, target in n.cases.items():
                if target not in ids:
                    raise WorkflowError(
                        f"Branch '{n.id}' sends '{value}' to '{target}', "
                        f"which does not exist.")
        if n.kind == "map":
            if not n.over:
                raise WorkflowError(f"Map node '{n.id}' has no 'over'.")
            for target in n.body:
                if target not in ids:
                    raise WorkflowError(
                        f"Map '{n.id}' runs '{target}', which does not exist.")
    _check_cycles(wf)


def _check_cycles(wf: Workflow) -> None:
    colour: dict[str, int] = {}

    def visit(node_id: str, trail: list[str]) -> None:
        state = colour.get(node_id, 0)
        if state == 1:
            loop = " -> ".join(trail[trail.index(node_id):] + [node_id])
            raise WorkflowError(f"These nodes depend on each other in a loop: {loop}")
        if state == 2:
            return
        colour[node_id] = 1
        node = wf.get(node_id)
        if node:
            for dep in node.needs:
                visit(dep, trail + [node_id])
        colour[node_id] = 2

    for n in wf.nodes:
        visit(n.id, [])


def _mini_yaml(text: str) -> Any:
    """A very small YAML reader, so workflows can be written by hand without
    taking a dependency. Supports mappings, lists, scalars, nesting by
    indentation, `key: value`, `- item`, quoted strings and block scalars (|).

    Deliberately not a full YAML implementation. Anything it cannot parse is
    reported with a line number rather than guessed at.
    """
    lines = text.splitlines()
    pos = 0

    def indent_of(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    def is_blank(line: str) -> bool:
        stripped = line.strip()
        return not stripped or stripped.startswith("#")

    def scalar(token: str) -> Any:
        token = token.strip()
        if not token:
            return ""
        # Inline flow list: [a, b, c] - by far the most common way people write
        # `needs:` and `tools:` by hand, so it has to work.
        if token.startswith("[") and token.endswith("]"):
            inner = token[1:-1].strip()
            return [scalar(part) for part in _split_flow(inner)] if inner else []
        if token.startswith("{") and token.endswith("}"):
            inner = token[1:-1].strip()
            out: dict[str, Any] = {}
            for part in _split_flow(inner):
                key, _, value = part.partition(":")
                if key.strip():
                    out[scalar(key)] = scalar(value)
            return out
        if token[0] in "\"'" and token[-1] == token[0] and len(token) > 1:
            return token[1:-1]
        low = token.lower()
        if low in ("true", "yes"):
            return True
        if low in ("false", "no"):
            return False
        if low in ("null", "~"):
            return None
        if token.lstrip("-").isdigit():
            return int(token)
        try:
            return float(token)
        except ValueError:
            return token

    def block(base: int) -> Any:
        nonlocal pos
        items: list[Any] = []
        mapping: dict[str, Any] = {}
        while pos < len(lines):
            line = lines[pos]
            if is_blank(line):
                pos += 1
                continue
            ind = indent_of(line)
            if ind < base:
                break
            if ind > base:
                raise ValueError(f"unexpected indentation on line {pos + 1}")
            body = line.strip()

            if body.startswith("- "):
                pos += 1
                inner = body[2:].strip()
                if ":" in inner and not inner.startswith(("\"", "'")):
                    key, _, rest = inner.partition(":")
                    entry: dict[str, Any] = {}
                    if rest.strip():
                        entry[key.strip()] = scalar(rest)
                    else:
                        entry[key.strip()] = block(base + 2) if pos < len(lines) else None
                    while pos < len(lines) and not is_blank(lines[pos]) \
                            and indent_of(lines[pos]) > base:
                        more = block(indent_of(lines[pos]))
                        if isinstance(more, dict):
                            entry.update(more)
                        else:
                            break
                    items.append(entry)
                else:
                    items.append(scalar(inner))
                continue

            if ":" not in body:
                raise ValueError(f"line {pos + 1} is not 'key: value'")
            key, _, rest = body.partition(":")
            key, rest = key.strip(), rest.strip()
            pos += 1
            if rest == "|":
                buf, inner_indent = [], None
                while pos < len(lines):
                    nxt = lines[pos]
                    if not nxt.strip():
                        buf.append("")
                        pos += 1
                        continue
                    if indent_of(nxt) <= base:
                        break
                    if inner_indent is None:
                        inner_indent = indent_of(nxt)
                    buf.append(nxt[inner_indent:])
                    pos += 1
                while buf and not buf[-1]:
                    buf.pop()
                mapping[key] = "\n".join(buf)
            elif rest:
                mapping[key] = scalar(rest)
            else:
                nxt = pos
                while nxt < len(lines) and is_blank(lines[nxt]):
                    nxt += 1
                if nxt < len(lines) and indent_of(lines[nxt]) > base:
                    mapping[key] = block(indent_of(lines[nxt]))
                else:
                    mapping[key] = None
        return mapping if mapping else items

    result = block(0)
    return result if result != [] else {}


def _split_flow(text: str) -> list[str]:
    """Split a flow-style list on commas, respecting quotes and nesting."""
    parts, buf, depth, quote = [], [], 0, ""
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch in "[{":
            depth += 1
            buf.append(ch)
        elif ch in "]}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]
