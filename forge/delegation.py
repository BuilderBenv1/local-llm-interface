"""Live subagent orchestration: delegation that is managed, not fire-and-pray.

An agent node given the delegate tool can spawn a child - another bounded
run_agent loop over an agent definition from the library - and stay in
charge of it while it runs:

    delegate(agent, task, ...)   starts it and returns a child id at once
    list_children()              status and token cost so far, live
    steer(child_id, message)     injected at the child's next turn boundary
    stop_child(child_id)         ends it and returns the partial output
    collect(child_id)            waits for the result, with its token cost

The graph stays deterministic: children live INSIDE one agent node's box,
they cannot outlive the run (the runner reaps them), and a child cannot
delegate further - one level of management, not a recursive org chart.

A delegation may declare an output_schema (JSON Schema). The child's final
answer is validated; on failure the errors are fed back for exactly one
retry, and a second failure surfaces as status 'invalid' with the errors -
never as quietly-wrong output. The validator is a deliberate in-house
subset (type, required, properties, items, enum) - a dependency for more
would be spent on schema features small local models cannot honour anyway.

The durable registry (the children table) is written by the child task
itself as it finishes, so what the table says a child did is what the child
actually did, crash or not.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from forge import state
from forge.harness.agent import AgentControl, run_agent
from forge.tools.base import ToolContext, ToolResult, ToolSpec

# Orchestrator tools never pass down to a child implicitly; a child that
# somehow asks for them is refused by the depth guard anyway.
ORCHESTRATOR_TOOLS = {"delegate", "list_children", "steer", "stop_child",
                      "collect"}


@dataclass
class ChildHandle:
    child_id: str
    agent: str
    control: AgentControl
    task: asyncio.Task | None = None


class ChildStore:
    def __init__(self, path=None):
        self._db = state.connect(path)

    def close(self) -> None:
        self._db.close()

    def start(self, *, child_id: str, parent_run_id: str, agent: str,
              task: str) -> None:
        self._db.execute(
            "INSERT INTO children (child_id, parent_run_id, agent, task, "
            "started_at) VALUES (?, ?, ?, ?, ?)",
            (child_id, parent_run_id, agent, task[:2000], time.time()))
        self._db.commit()

    def finish(self, child_id: str, *, status: str, output: str = "",
               error: str = "", tokens_in: int = 0,
               tokens_out: int = 0) -> None:
        cur = self._db.execute(
            "UPDATE children SET status = ?, output = ?, error = ?, "
            "tokens_in = ?, tokens_out = ?, ended_at = ? WHERE child_id = ?",
            (status, output, error[:2000], tokens_in, tokens_out,
             time.time(), child_id))
        if cur.rowcount == 0:
            raise KeyError(f"No child '{child_id}'.")
        self._db.commit()

    def get(self, child_id: str) -> dict[str, Any] | None:
        r = self._db.execute("SELECT * FROM children WHERE child_id = ?",
                             (child_id,)).fetchone()
        return dict(r) if r else None

    def for_parent(self, parent_run_id: str) -> list[dict]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM children WHERE parent_run_id = ? "
            "ORDER BY started_at", (parent_run_id,))]


# ---------------------------------------------------------- schema checks --
def validate_json(value: Any, schema: dict, path: str = "$") -> list[str]:
    """The in-house JSON Schema subset: type, required, properties, items,
    enum. Returns human-readable errors a model can act on."""
    errors: list[str] = []
    expected = schema.get("type")
    if expected:
        accepts = {
            "object": lambda v: isinstance(v, dict),
            "array": lambda v: isinstance(v, list),
            "string": lambda v: isinstance(v, str),
            "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
            "number": lambda v: (isinstance(v, (int, float))
                                 and not isinstance(v, bool)),
            "boolean": lambda v: isinstance(v, bool),
            "null": lambda v: v is None,
        }.get(expected)
        if accepts is not None and not accepts(value):
            return [f"{path}: expected {expected}, "
                    f"got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: required and missing")
        for key, sub in (schema.get("properties") or {}).items():
            if key in value and isinstance(sub, dict):
                errors.extend(validate_json(value[key], sub, f"{path}.{key}"))
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            errors.extend(validate_json(item, schema["items"], f"{path}[{i}]"))
    return errors


def parse_output(text: str) -> tuple[Any, str]:
    """Find the JSON in a model's answer: a fenced block first, then the
    widest brace/bracket span. Returns (value, error)."""
    fenced = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    candidate = (fenced.group(1) if fenced else text).strip()
    try:
        return json.loads(candidate), ""
    except json.JSONDecodeError:
        span = re.search(r"[\[{].*[\]}]", candidate, re.DOTALL)
        if span:
            try:
                return json.loads(span.group(0)), ""
            except json.JSONDecodeError as e:
                return None, f"the JSON does not parse: {e}"
        return None, "no JSON found in the answer"


# ------------------------------------------------------------- the child --
async def _run_child(runner, child_id: str, control: AgentControl,
                     definition, model: str, task_text: str, tools: list,
                     ctx: ToolContext, schema: dict | None,
                     max_tool_calls: int) -> None:
    """The child's whole life, including writing its own obituary - the
    durable row is updated by this task, so it reflects what really ran."""
    status, output, error = "done", "", ""
    tokens = (0, 0)
    try:
        result = await run_agent(
            runner.engine, model, definition.prompt, task_text, tools, ctx,
            max_tool_calls=max_tool_calls,
            max_output_tokens=2048,
            context_window=runner.context_window,
            temperature=definition.temperature,
            control=control)
        output = result.text
        tokens = (result.prompt_tokens, result.output_tokens)
        if result.stopped:
            status = "stopped"
        elif schema is not None:
            errors = _check_schema(output, schema)
            if errors:
                retry_task = (
                    f"{task_text}\n\nYour previous answer was:\n{output}\n\n"
                    f"It failed validation:\n- " + "\n- ".join(errors) +
                    f"\n\nThe required schema is:\n{json.dumps(schema)}\n\n"
                    f"Answer again with ONLY conforming JSON.")
                retry = await run_agent(
                    runner.engine, model, definition.prompt, retry_task,
                    [], ctx, max_tool_calls=0, max_output_tokens=2048,
                    context_window=runner.context_window,
                    temperature=definition.temperature, control=control)
                output = retry.text
                tokens = (tokens[0] + retry.prompt_tokens,
                          tokens[1] + retry.output_tokens)
                errors = _check_schema(output, schema)
                if errors:
                    status, error = "invalid", "; ".join(errors)
    except asyncio.CancelledError:
        status, output, error = "stopped", control.partial, "parent run ended"
        tokens = (control.tokens_in, control.tokens_out)
    except Exception as e:                                      # noqa: BLE001
        status, output, error = "failed", control.partial, str(e)
        tokens = (control.tokens_in, control.tokens_out)
    store = ChildStore()
    try:
        store.finish(child_id, status=status, output=output, error=error,
                     tokens_in=tokens[0], tokens_out=tokens[1])
    finally:
        store.close()


def _check_schema(text: str, schema: dict) -> list[str]:
    value, parse_error = parse_output(text)
    if parse_error:
        return [parse_error]
    return validate_json(value, schema)


def _cost_footer(row: dict) -> str:
    return (f"\n\n[delegation cost: {row['tokens_in']:,} tokens in / "
            f"{row['tokens_out']:,} out]")


# ----------------------------------------------------------------- tools --
class Delegate:
    spec = ToolSpec(
        name="delegate",
        description=("Hand a task to another agent, which runs in the "
                     "background. Returns a child id at once; use collect "
                     "to wait for the result, steer to course-correct, "
                     "stop_child to end it early, list_children to see all."),
        parameters={
            "type": "object",
            "properties": {
                "agent": {"type": "string",
                          "description": "The agent to delegate to, e.g. "
                                         "researcher."},
                "task": {"type": "string", "description": "What it must do."},
                "tools": {"type": "string",
                          "description": "Comma-separated tool names for the "
                                         "child. Defaults to the agent's own."},
                "output_schema": {"type": "string",
                                  "description": "Optional JSON Schema the "
                                                 "final answer must match."},
                "max_tool_calls": {"type": "integer",
                                   "description": "Tool-call budget, "
                                                  "default 8."},
            },
            "required": ["agent", "task"],
        },
    )

    def __init__(self, runner):
        self._runner = runner

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if "/child/" in ctx.run_id:
            return ToolResult(False, error=(
                "A delegated agent cannot delegate further. Do the task "
                "yourself, or report back what needs doing."))
        agent_name = str(args.get("agent", "")).strip()
        task_text = str(args.get("task", "")).strip()
        if not task_text:
            return ToolResult(False, error="The task was empty.")
        definition = self._runner.agents.get(agent_name)
        if definition is None:
            names = ", ".join(sorted(self._runner.agents))
            return ToolResult(False, error=(
                f"No agent called '{agent_name}'. Available: {names}."))

        schema = None
        raw_schema = str(args.get("output_schema", "")).strip()
        if raw_schema:
            try:
                schema = json.loads(raw_schema)
            except json.JSONDecodeError:
                schema = None
            if not isinstance(schema, dict):
                return ToolResult(False, error=(
                    "output_schema must be one JSON Schema object, e.g. "
                    '{"type": "object", "required": ["title"]}.'))

        model = definition.model or self._runner.default_model
        if not model and self._runner.router is not None:
            from forge.llm import estimate_tokens
            from forge.routing import NoEligibleEngine, TaskSpec, complexity_of
            try:
                decision = self._runner.router.route(TaskSpec(
                    task_type=definition.task_type or "general",
                    complexity=complexity_of(definition.effort or "medium"),
                    context_tokens=estimate_tokens(task_text) + 4096,
                    adapters=("ollama",),
                    requested_by=f"{ctx.run_id}/delegate"))
                model = decision.engine_id
            except NoEligibleEngine as e:
                return ToolResult(False, error=str(e))
        if not model:
            return ToolResult(False, error="No model is configured to run "
                                           "the child.")

        requested = [t.strip() for t in str(args.get("tools", "")).split(",")
                     if t.strip()]
        names = [n for n in (requested or definition.default_tools)
                 if n not in ORCHESTRATOR_TOOLS]
        tools = self._runner.tools.subset(names)
        try:
            budget = min(16, max(1, int(args.get("max_tool_calls") or 8)))
        except (TypeError, ValueError):
            budget = 8

        child_id = state.new_id()[:12]
        store = ChildStore()
        try:
            store.start(child_id=child_id, parent_run_id=ctx.run_id,
                        agent=agent_name, task=task_text)
        finally:
            store.close()
        control = AgentControl()
        child_ctx = ToolContext(workspace=ctx.workspace,
                                run_id=f"{ctx.run_id}/child/{child_id}",
                                emit=ctx.emit,
                                settings={"agent": agent_name})
        handle = ChildHandle(child_id, agent_name, control)
        handle.task = asyncio.create_task(_run_child(
            self._runner, child_id, control, definition, model, task_text,
            tools, child_ctx, schema, budget))
        self._runner.children[child_id] = handle
        return ToolResult(True, output=(
            f"Delegated to {agent_name} as child {child_id}. It runs in the "
            f"background. Use collect (id: {child_id}) to wait for its "
            f"result, steer to redirect it, stop_child to end it."),
            data={"child_id": child_id, "agent": agent_name, "model": model})


class ListChildren:
    spec = ToolSpec(
        name="list_children",
        description="List the agents you have delegated to: status and "
                    "token cost so far.",
        parameters={"type": "object", "properties": {}, "required": []},
    )

    def __init__(self, runner):
        self._runner = runner

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        store = ChildStore()
        try:
            rows = store.for_parent(ctx.run_id)
        finally:
            store.close()
        if not rows:
            return ToolResult(True, output="No children delegated yet.")
        lines = []
        for row in rows:
            handle = self._runner.children.get(row["child_id"])
            tokens_in, tokens_out = row["tokens_in"], row["tokens_out"]
            if handle and handle.task and not handle.task.done():
                tokens_in = handle.control.tokens_in
                tokens_out = handle.control.tokens_out
            seconds = (row["ended_at"] or time.time()) - row["started_at"]
            lines.append(f"{row['child_id']}  {row['agent']}  "
                         f"{row['status']}  {tokens_in:,} in / "
                         f"{tokens_out:,} out  {seconds:.0f}s")
        return ToolResult(True, output="\n".join(lines),
                          data={"count": len(rows)})


class Steer:
    spec = ToolSpec(
        name="steer",
        description=("Send a course-correction to a running child. It is "
                     "injected at the child's next turn."),
        parameters={
            "type": "object",
            "properties": {
                "child_id": {"type": "string", "description": "The child."},
                "message": {"type": "string",
                            "description": "The correction."},
            },
            "required": ["child_id", "message"],
        },
    )

    def __init__(self, runner):
        self._runner = runner

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        child_id = str(args.get("child_id", "")).strip()
        message = str(args.get("message", "")).strip()
        if not message:
            return ToolResult(False, error="The message was empty.")
        handle = self._runner.children.get(child_id)
        if handle is None:
            return ToolResult(False, error=f"No child '{child_id}' in this "
                                           f"run. Use list_children.")
        if handle.task is None or handle.task.done():
            return ToolResult(False, error=(
                f"Child {child_id} already finished - there is nothing to "
                f"steer. Use collect to read its result."))
        handle.control.steer.append(message)
        return ToolResult(True, output=(
            f"Queued. {handle.agent} ({child_id}) will see it at its next "
            f"turn."))


class StopChild:
    spec = ToolSpec(
        name="stop_child",
        description=("Terminate a running child at its next turn and get "
                     "its partial output."),
        parameters={
            "type": "object",
            "properties": {
                "child_id": {"type": "string", "description": "The child."},
                "keep_partial": {"type": "boolean",
                                 "description": "Return the partial output "
                                                "(default true)."},
            },
            "required": ["child_id"],
        },
    )

    def __init__(self, runner):
        self._runner = runner

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        child_id = str(args.get("child_id", "")).strip()
        keep = args.get("keep_partial", True)
        keep = keep if isinstance(keep, bool) else str(keep).lower() != "false"
        handle = self._runner.children.get(child_id)
        if handle is None:
            return ToolResult(False, error=f"No child '{child_id}' in this "
                                           f"run. Use list_children.")
        handle.control.stop = True
        if handle.task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(handle.task), 120)
            except asyncio.TimeoutError:
                handle.task.cancel()
                try:
                    await handle.task
                except Exception:                               # noqa: BLE001
                    pass
        store = ChildStore()
        try:
            row = store.get(child_id) or {}
        finally:
            store.close()
        partial = row.get("output", "") if keep else ""
        body = (f"Stopped {child_id}."
                + (f" Partial output:\n{partial}" if partial
                   else " It had produced no output yet."))
        return ToolResult(True, output=body + _cost_footer(row),
                          data={"child_id": child_id,
                                "tokens_in": row.get("tokens_in", 0),
                                "tokens_out": row.get("tokens_out", 0)})


class Collect:
    spec = ToolSpec(
        name="collect",
        description="Wait for a delegated child to finish and return its "
                    "result, with its token cost.",
        parameters={
            "type": "object",
            "properties": {
                "child_id": {"type": "string", "description": "The child."},
            },
            "required": ["child_id"],
        },
    )

    def __init__(self, runner):
        self._runner = runner

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        child_id = str(args.get("child_id", "")).strip()
        handle = self._runner.children.get(child_id)
        if handle is not None and handle.task is not None:
            try:
                await handle.task
            except Exception:                                   # noqa: BLE001
                pass
        store = ChildStore()
        try:
            row = store.get(child_id)
        finally:
            store.close()
        if row is None or row["parent_run_id"] != ctx.run_id:
            return ToolResult(False, error=f"No child '{child_id}' in this "
                                           f"run. Use list_children.")
        footer = _cost_footer(row)
        data = {"child_id": child_id, "status": row["status"],
                "tokens_in": row["tokens_in"], "tokens_out": row["tokens_out"]}
        if row["status"] == "invalid":
            return ToolResult(False, output=row["output"] + footer,
                              error=(f"The child's output failed the "
                                     f"declared schema even after a retry: "
                                     f"{row['error']}"), data=data)
        if row["status"] == "failed":
            return ToolResult(False, output=row["output"] + footer,
                              error=f"The child failed: {row['error']}",
                              data=data)
        return ToolResult(True, output=(row["output"] or "(no output)")
                          + footer, data=data)


def register_tools(registry, runner) -> None:
    """Give a run its orchestrator tools. Nodes still opt in per-node via
    `tools:` - registration only makes them available to declare."""
    for tool in (Delegate(runner), ListChildren(runner), Steer(runner),
                 StopChild(runner), Collect(runner)):
        registry.register(tool)


async def reap(runner) -> None:
    """A run that ends does not orphan children: anything still going is
    stopped, and its row records the partial work."""
    for handle in getattr(runner, "children", {}).values():
        if handle.task is not None and not handle.task.done():
            handle.control.stop = True
            handle.task.cancel()
            try:
                await handle.task
            except Exception:                                   # noqa: BLE001
                pass
