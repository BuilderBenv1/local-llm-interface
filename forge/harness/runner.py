"""The harness: walks the graph and runs each node.

Control flow lives here, in Python, and nowhere else. No model decides what
runs next. The model's influence is confined to agent nodes (which choose tool
calls inside a bounded loop) and branch nodes (which pick from a fixed set of
named cases).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from forge import delegation, peers
from forge.agents import AgentDef
from forge.library import load_agents
from forge.harness import agent as agent_node
from forge.harness.graph import Node, Workflow
from forge.llm import Engine, ModelUnavailable, OllamaError, estimate_tokens
from forge.routing import Decision, NoEligibleEngine, Router, TaskSpec, complexity_of
from forge.tools.base import Tool, ToolContext, ToolRegistry, ToolResult
from forge.tools import procs

TEMPLATE = re.compile(r"\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}")


@dataclass
class RunState:
    id: str
    workflow: str
    status: str = "running"          # running | done | failed | stopped
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    channels: dict[str, dict[str, Any]] = field(default_factory=dict)
    error: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    # Everything below exists so a run can be picked up again after the process
    # that was running it goes away. A run held only in memory is a run you lose.
    workflow_id: str = ""            # the yaml this came from
    model: str = ""
    context_window: int = 16384
    inputs: dict[str, Any] = field(default_factory=dict)
    nodes: dict[str, dict[str, str]] = field(default_factory=dict)
    resumed: int = 0
    no_change: bool = False          # monitor mode skipped the agent steps


class EventLog:
    """Append-only. Doubles as the replay source for the UI, so a browser that
    connects late still sees the whole run."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._subscribers: list[asyncio.Queue] = []

    async def emit(self, kind: str, data: dict) -> dict:
        self._seq += 1
        event = {"seq": self._seq, "kind": kind, "ts": time.time(), "data": data}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event) + "\n")
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass                      # a slow reader must not stall the run
        return event

    def replay(self, from_seq: int = 0) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue                  # a torn final line after a crash
            if event.get("seq", 0) > from_seq:
                out.append(event)
        return out

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)


class Runner:
    def __init__(
        self,
        workflow: Workflow,
        *,
        engine: Engine,
        tools: ToolRegistry,
        workspace: Path,
        run_dir: Path,
        agents: dict[str, AgentDef] | None = None,
        default_model: str = "",
        context_window: int = 16384,
        inputs: dict[str, Any] | None = None,
        workflow_id: str = "",
        router: Router | None = None,
        monitor: bool = False,
        monitor_hash: str = "",
    ):
        self.wf = workflow
        self.engine = engine
        self.tools = tools
        self.workspace = workspace
        self.run_dir = run_dir
        self.agents = {**load_agents()[0], **(agents or {})}
        self.default_model = default_model
        self.context_window = context_window
        # Capability routing. Engages only where nothing pinned a model - an
        # explicit choice on the node, the agent, or the run always wins.
        self.router = router
        self._decisions: dict[str, Decision] = {}     # node id -> logged decision
        self._signals: dict[str, dict] = {}           # node id -> outcome detail
        # Monitor mode (scheduled jobs): hash what the tool nodes observed
        # and skip the agent steps when nothing changed since the last
        # reported run. observed_hash is what THIS run saw; the caller
        # persists it only when the run reports.
        self.monitor = monitor
        self.monitor_hash = monitor_hash
        self.observed_hash = ""
        # Delegated children, by id. The orchestrator tools are registered
        # here because only the runner can bind them to this run's engine
        # and agent library; nodes still opt in per-node via `tools:`.
        self.children: dict[str, delegation.ChildHandle] = {}
        delegation.register_tools(self.tools, self)
        self.state = RunState(id=run_dir.name, workflow=workflow.name,
                              workflow_id=workflow_id, model=default_model,
                              context_window=context_window,
                              inputs=dict(inputs or {}))
        self.state.channels["run"] = dict(inputs or {})
        self.log = EventLog(run_dir / "events.jsonl")
        self._stop = False

        self.workspace.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def stop(self) -> None:
        self._stop = True

    # ------------------------------------------------------------ resume --
    def _save_state(self) -> None:
        """Checkpoint to disk.

        Called after every node rather than only at the end, because the state
        that matters is the state of a run that did not reach the end. A run
        held only in memory dies silently with its process and leaves a
        directory that looks, forever, like it is still going.
        """
        self.state.nodes = {n.id: {"status": n.status, "error": n.error}
                            for n in self.wf.nodes}
        payload = json.dumps({**vars(self.state)}, indent=2, default=str)
        tmp = self.run_dir / "state.tmp"
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(self.run_dir / "state.json")

    def restore(self, saved: dict) -> None:
        """Rebuild in-memory state from a checkpoint so the run can continue.

        Work that finished stays finished. Work that failed, or was still in
        flight when the process died, goes back to pending so it is attempted
        again - resuming into the same failure would be pointless. A step
        skipped because a branch was not taken stays skipped; that was a
        decision, not a casualty.
        """
        self.state.channels = saved.get("channels") or {"run": dict(self.state.inputs)}
        self.state.tokens_in = int(saved.get("tokens_in") or 0)
        self.state.tokens_out = int(saved.get("tokens_out") or 0)
        self.state.started_at = float(saved.get("started_at") or self.state.started_at)
        self.state.resumed = int(saved.get("resumed") or 0) + 1
        self.state.status = "running"
        self.state.ended_at = None
        self.state.error = ""

        for node in self.wf.nodes:
            record = (saved.get("nodes") or {}).get(node.id) or {}
            status = record.get("status", "pending")
            error = record.get("error", "") or ""
            if status == "done":
                node.status, node.error = "done", ""
            elif status == "skipped" and error == "not taken":
                node.status, node.error = "skipped", error
            else:
                node.status, node.error = "pending", ""

    # ------------------------------------------------------------ helpers --
    def resolve(self, node: Node, text: str) -> str:
        """Fill {{name}} placeholders from this node's declared inputs and the
        run's own inputs. Anything not declared is simply not visible."""
        scope: dict[str, Any] = dict(self.state.channels.get("run", {}))
        for local, ref in node.inputs.items():
            source, _, channel = ref.partition(".")
            scope[local] = self.state.channels.get(source, {}).get(channel or "text", "")

        def swap(m: re.Match) -> str:
            key = m.group(1)
            if key in scope:
                return str(scope[key])
            source, _, channel = key.partition(".")
            value = self.state.channels.get(source, {}).get(channel or "text")
            return str(value) if value is not None else m.group(0)

        return TEMPLATE.sub(swap, text)

    def publish(self, node: Node, channel: str, value: Any) -> None:
        self.state.channels.setdefault(node.id, {})[channel] = value

    def tools_for(self, node: Node) -> list[Tool]:
        return self.tools.subset(node.tools)

    def _next(self) -> Node | None:
        """Prefer a node whose model is already loaded.

        Swapping models on a local machine evicts the previous one and costs
        several seconds, so batching by model turns N reloads into one.
        """
        ready = self.wf.ready()
        if not ready:
            return None
        loaded = getattr(self.engine, "_pinned_ctx", {})
        for n in ready:
            if n.kind != "agent":
                continue
            try:
                if self._model_for(n) in loaded:
                    return n
            except NoEligibleEngine:
                continue          # scheduling preference only; the node itself
                                  # will fail with the full explanation
        return ready[0]

    def _model_for(self, node: Node) -> str:
        if node.model:
            return node.model
        definition = self.agents.get(node.agent)
        if definition and definition.model:
            return definition.model
        if self.router is not None and not self.default_model:
            return self._route(node).engine_id
        return self.default_model

    def _route(self, node: Node) -> Decision:
        """Ask the capability store which engine takes this node.

        Routed once per node and cached: the decision is logged in the store,
        and logging a fresh one every time the scheduler peeks would fabricate
        history. Only engines this harness can execute are eligible - agent
        nodes run through the local engine, so the adapter filter says
        'ollama'; hosted engines stay routable from surfaces that drive them.
        """
        cached = self._decisions.get(node.id)
        if cached is not None:
            return cached
        definition = self.agents.get(node.agent)
        effort = node.complexity or (definition.effort if definition else "")
        task = TaskSpec(
            task_type=(definition.task_type
                       if definition and definition.task_type else "general"),
            complexity=complexity_of(effort),
            context_tokens=(estimate_tokens(node.prompt)
                            + node.max_output_tokens + 2048),
            adapters=("ollama",),
            requested_by=f"{self.state.id}/{node.id}",
        )
        decision = self.router.route(task)
        self._decisions[node.id] = decision
        return decision

    # ---------------------------------------------------------------- run --
    async def run(self) -> RunState:
        await self.log.emit("run.start", {
            "workflow": self.wf.name,
            "nodes": [{"id": n.id, "kind": n.kind, "title": n.label}
                      for n in self.wf.nodes],
            "resumed": self.state.resumed,
        })
        self._save_state()
        try:
            while not self.wf.finished():
                if self._stop:
                    self.state.status = "stopped"
                    break
                for n in self.wf.blocked():
                    n.status = "skipped"
                    n.error = "a step it depends on did not finish"
                    await self.log.emit("node.end", {"id": n.id, "status": "skipped",
                                                     "error": n.error})
                node = self._next()
                if node is None:
                    break
                if await self._monitor_gate(node):
                    break
                await self._run_node(node)
        except Exception as e:                                  # noqa: BLE001
            self.state.status = "failed"
            self.state.error = str(e)
            await self.log.emit("run.error", {"message": str(e)})

        await delegation.reap(self)
        await procs.reap(self.state.id)
        # Playwright is optional, so the browser module is not imported here.
        # If nothing has loaded it, no run can have opened a page to close.
        browser = sys.modules.get("forge.tools.browser")
        if browser is not None:
            await browser.MANAGER.close_page(self.state.id)
        if self.state.status == "running":
            failed = [n for n in self.wf.nodes if n.status == "failed"]
            self.state.status = "failed" if failed else "done"
        self.state.ended_at = time.time()
        await self.log.emit("run.end", {
            "status": self.state.status,
            "tokens_in": self.state.tokens_in,
            "tokens_out": self.state.tokens_out,
            "seconds": round((self.state.ended_at - self.state.started_at), 1),
        })
        self._save_state()
        return self.state

    async def _monitor_gate(self, node: Node) -> bool:
        """Monitor mode: at the first agent step, hash what the tool nodes
        observed this run. Unchanged against the last reported run means the
        model has nothing new to look at - every remaining step is skipped,
        no LLM call happens, and the run ends as a logged no-change.

        A run with nothing observed yet (no finished tool nodes) never
        gates: there is no input to compare, so the agent must run.
        """
        if not self.monitor or node.kind != "agent" or self.observed_hash:
            return False
        self.observed_hash = self._hash_observed()
        if not self.observed_hash or self.observed_hash != self.monitor_hash:
            return False
        self.state.no_change = True
        for n in self.wf.nodes:
            if n.status == "pending":
                n.status, n.error = "skipped", "no change observed"
                await self.log.emit("node.end", {"id": n.id,
                                                 "status": "skipped",
                                                 "error": n.error})
        await self.log.emit("run.no_change", {"hash": self.observed_hash})
        return True

    def _hash_observed(self) -> str:
        """A stable hash over everything the tool nodes published."""
        observed = {n.id: self.state.channels.get(n.id, {})
                    for n in self.wf.nodes
                    if n.kind == "tool" and n.status == "done"}
        observed = {k: v for k, v in observed.items() if v}
        if not observed:
            return ""
        payload = json.dumps(observed, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def _run_node(self, node: Node) -> None:
        node.status = "running"
        # Routing can refuse (no eligible engine). That refusal is this node's
        # failure, reported with the router's full explanation - never a
        # silent fall-back to whatever model happens to be around.
        try:
            model_label = self._model_for(node) if node.kind == "agent" else ""
        except NoEligibleEngine as e:
            node.status, node.error = "failed", str(e)
            await self.log.emit("node.start", {"id": node.id, "kind": node.kind,
                                               "title": node.label, "model": ""})
            await self.log.emit("node.end", {"id": node.id, "status": "failed",
                                             "error": node.error, "seconds": 0})
            self._save_state()
            return

        await self.log.emit("node.start", {"id": node.id, "kind": node.kind,
                                           "title": node.label,
                                           "model": model_label})
        started = time.time()
        failure_kind = ""
        try:
            handler = {
                "agent": self._run_agent,
                "tool": self._run_tool,
                "branch": self._run_branch,
                "map": self._run_map,
                "human": self._run_human,
                "subflow": self._run_subflow,
            }.get(node.kind)
            if handler is None:
                raise RuntimeError(f"'{node.kind}' is not a node kind Forge knows.")
            await handler(node)
            node.status = "done"
        except ModelUnavailable as e:
            node.status, node.error, failure_kind = "failed", str(e), "unavailable"
        except OllamaError as e:
            node.status, node.error, failure_kind = "failed", str(e), "engine_error"
        except Exception as e:                                  # noqa: BLE001
            node.status, node.error, failure_kind = "failed", str(e), "error"

        await self.log.emit("node.end", {
            "id": node.id, "status": node.status, "error": node.error,
            "seconds": round(time.time() - started, 1),
        })
        await self._record_outcome(node, started, failure_kind)
        self._save_state()

    async def _record_outcome(self, node: Node, started: float,
                              failure_kind: str) -> None:
        """Close the routing loop: what the chosen engine actually did goes
        back into the capability store, so the next decision knows."""
        decision = self._decisions.get(node.id)
        if decision is None or self.router is None:
            return
        signals = self._signals.pop(node.id, {})
        ok = node.status == "done"
        try:
            self.router.record_outcome(
                decision, ok=ok,
                quality=signals.get("quality") if ok else 0.0,
                failure_kind=(signals.get("failure_kind", "") if ok
                              else failure_kind),
                detail=node.error,
                latency_ms=round((time.time() - started) * 1000, 1),
                tokens_in=signals.get("tokens_in"),
                tokens_out=signals.get("tokens_out"),
            )
        except Exception as e:                                  # noqa: BLE001
            await self.log.emit("node.warning", {
                "id": node.id,
                "message": f"The routing outcome could not be recorded: {e}"})

    # ----------------------------------------------------------- handlers --
    async def _run_agent(self, node: Node) -> None:
        definition = self.agents.get(node.agent) or AgentDef(name=node.agent or "agent")
        model = self._model_for(node)
        if not model:
            raise RuntimeError("No model is configured for this step.")

        task = self.resolve(node, node.prompt)
        # Peer messages addressed to this agent handle, injected the moment a
        # node for the handle starts. Delivery is at most once: the messages
        # are marked delivered here, before run_agent, so a node that then
        # dies on a model error has consumed them without any model seeing
        # them. The row itself survives and stays readable in the thread.
        # The intended order is to mark them when the node completes, which
        # makes delivery at least once.
        inbox = peers.deliver(definition.name)
        if inbox:
            task = peers.render_inbox(inbox) + "\n\n" + task
            await self.log.emit("node.inbox", {"id": node.id,
                                               "count": len(inbox)})
        ctx = ToolContext(
            workspace=self.workspace, run_id=self.state.id,
            emit=lambda kind, data: self.log.emit(f"node.{kind}",
                                                  {"id": node.id, **data}),
            settings={"agent": definition.name},
        )

        async def on_event(kind: str, data: dict) -> None:
            await self.log.emit(kind, {"id": node.id, **data})

        def on_text(chunk: str) -> None:
            asyncio.create_task(self.log.emit("node.text",
                                              {"id": node.id, "t": chunk}))

        result = await agent_node.run_agent(
            self.engine, model, definition.prompt, task,
            self.tools_for(node), ctx,
            max_tool_calls=node.max_tool_calls,
            min_tool_calls=node.min_tool_calls,
            require_writes=node.require_writes,
            max_output_tokens=node.max_output_tokens,
            context_window=self.context_window,
            temperature=definition.temperature,
            on_text=on_text, on_event=on_event,
        )
        self.state.tokens_in += result.prompt_tokens
        self.state.tokens_out += result.output_tokens
        self.publish(node, node.output, result.text)
        self.publish(node, "tool_calls", result.tool_calls)

        # Quality signal for the routing outcome log. A cut-off answer or a
        # forced landing is a degraded success, and saying so is what lets
        # the router learn which engines run out of road on this work.
        quality, failure_kind = 1.0, ""
        if result.truncated:
            quality, failure_kind = 0.5, "truncated"
        elif result.hit_limit:
            quality, failure_kind = 0.7, "hit_tool_limit"
        self._signals[node.id] = {
            "quality": quality, "failure_kind": failure_kind,
            "tokens_in": result.prompt_tokens, "tokens_out": result.output_tokens,
        }

        if result.truncated:
            await self.log.emit("node.warning", {
                "id": node.id,
                "message": "The reply was cut short even after continuing. "
                           "Raise max_output_tokens or narrow this step."})

    async def _run_tool(self, node: Node) -> None:
        tool = self.tools.get(node.tool)
        if tool is None:
            raise RuntimeError(f"There is no tool called '{node.tool}'.")
        args = {k: self.resolve(node, v) if isinstance(v, str) else v
                for k, v in node.args.items()}
        ctx = ToolContext(
            workspace=self.workspace, run_id=self.state.id,
            emit=lambda kind, data: self.log.emit(f"node.{kind}",
                                                  {"id": node.id, **data}),
        )
        outcome: ToolResult = await tool.run(args, ctx)
        self.publish(node, node.output, outcome.output)
        self.publish(node, "ok", outcome.ok)
        self.publish(node, "data", outcome.data)
        if not outcome.ok:
            raise RuntimeError(outcome.error)

    async def _run_branch(self, node: Node) -> None:
        source, _, channel = node.when.partition(".")
        value = self.state.channels.get(source, {}).get(channel or "text", "")
        chosen = None
        for case, target in node.cases.items():
            if case == "*":
                continue
            if str(value).strip().lower() == case.strip().lower() \
                    or case.strip().lower() in str(value).strip().lower():
                chosen = target
                break
        if chosen is None:
            chosen = node.cases.get("*")
        # Everything the branch did not choose is skipped, along with its chain.
        for case, target in node.cases.items():
            if target != chosen:
                other = self.wf.get(target)
                if other and other.status == "pending":
                    other.status = "skipped"
                    await self.log.emit("node.end", {"id": target, "status": "skipped",
                                                     "error": "not taken"})
        self.publish(node, node.output, chosen or "")
        await self.log.emit("node.branch", {"id": node.id, "value": str(value)[:200],
                                            "chose": chosen})

    async def _run_map(self, node: Node) -> None:
        source, _, channel = node.over.partition(".")
        raw = self.state.channels.get(source, {}).get(channel or "text", [])
        if isinstance(raw, str):
            items = [ln.strip("-• \t") for ln in raw.splitlines() if ln.strip()]
        else:
            items = list(raw)
        results = []
        for index, item in enumerate(items[:64]):        # a sane upper bound
            self.state.channels.setdefault(node.id, {})["item"] = item
            self.state.channels[node.id]["index"] = index
            for target in node.body:
                child = self.wf.get(target)
                if child is None:
                    continue
                child.status = "pending"
                await self._run_node(child)
                results.append(self.state.channels.get(target, {}).get(child.output))
        self.publish(node, node.output, results)
        self.publish(node, "count", len(results))

    async def _run_human(self, node: Node) -> None:
        # Pausing for a person is a UI concern; in a headless run it is a no-op
        # so that scheduled workflows never hang waiting for someone.
        self.publish(node, node.output, self.resolve(node, node.prompt))
        await self.log.emit("node.human", {"id": node.id,
                                           "message": self.resolve(node, node.prompt)})

    async def _run_subflow(self, node: Node) -> None:
        raise RuntimeError("Sub-workflows are not available yet.")
