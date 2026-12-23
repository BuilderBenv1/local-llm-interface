"""The local web server: authoring, running, and watching workflows.

Binds to 127.0.0.1. Runs execute as background tasks and stream their event log
over SSE, so the browser can be closed and reopened mid-run without losing
anything - the log on disk is the source of truth and is replayed on connect.
"""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from forge import chat as chatmod
from forge import claude_code
from forge import kimi as kimimod
from forge import discover, hub, profile as profiles, pull
from forge import jobs as jobsmod
from forge import library, mcp
from forge.approvals import ApprovalStore
from forge.harness.graph import WorkflowError, load
from forge.harness.runner import Runner
from forge.llm import Engine
from forge.routing import Router, RoutingStore
from forge.routing import seed as routing_seed
from forge.tools import procs
from forge.tools.base import ToolContext
from forge.tools.browser import MANAGER, build_browser_tools
from forge.tools.registry import build_registry

STATIC = Path(__file__).parent / "static"


NL = chr(10)


def sse(kind: str, data: dict) -> str:
    """One server-sent-event frame."""
    return f"event: {kind}{NL}data: {json.dumps(data)}{NL}{NL}"

# Three sweeps a day: often enough to catch a model the week it lands, rare
# enough that it is never the reason the machine is busy.
SWEEP_EVERY = 8 * 60 * 60

HOME = Path.home() / ".forge"
RUNS = HOME / "runs"
WORKFLOWS = Path("workflows")


class Live:
    """One in-flight run."""

    def __init__(self, run_id: str, runner: Runner, task: asyncio.Task):
        self.run_id, self.runner, self.task = run_id, runner, task

def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Defined ahead of the app because FastAPI takes it at construction.
        # _sweep, _job_loop, live and engine are bound further down in create_app; they
        # are looked up when the server starts, by which time all exist.
        app.state.sweeper = asyncio.create_task(_sweep())
        app.state.job_loop = asyncio.create_task(_job_loop())
        yield
        # Not in a finally: like the shutdown hook this replaces, it runs on
        # an orderly shutdown only.
        for name in ("sweeper", "job_loop"):
            task = getattr(app.state, name, None)
            if task:
                task.cancel()
        for entry in live.values():
            entry.runner.stop()
        # Stopping a runner only asks it to stop, and its teardown may not run
        # before the loop closes. Chats have no teardown at all. Reaping every
        # owner here is what keeps a server started by either from outliving
        # Forge.
        await procs.reap()
        await MANAGER.close()
        await engine.aclose()

    app = FastAPI(title="Forge", docs_url=None, redoc_url=None,
                  lifespan=lifespan)
    engine = Engine()
    live: dict[str, Live] = {}

    async def _build_router() -> Router:
        """A router over a freshly seeded capability store, so a routed run
        starts from what this machine can reach right now."""
        store = RoutingStore()
        await routing_seed.sync(store, engine)
        return Router(store)

    RUNS.mkdir(parents=True, exist_ok=True)
    WORKFLOWS.mkdir(parents=True, exist_ok=True)

    async def _job_loop() -> None:
        """Run scheduled jobs as they come due. 30-second resolution is
        plenty for schedules measured in minutes."""
        while True:
            try:
                store = jobsmod.JobStore()
                try:
                    await jobsmod.tick(store, engine)
                finally:
                    store.close()
            except asyncio.CancelledError:
                raise
            except Exception:                                   # noqa: BLE001
                pass                # a broken tick must not kill the loop
            await asyncio.sleep(30)

    async def _sweep() -> None:
        """Scan Hugging Face a few times a day, in the background.

        Judged by a local model, because this runs unattended and unattended
        spending is how a nice feature becomes a bill. Asking Claude is a
        button, never a timer.
        """
        while True:
            try:
                previous = discover.load()
                stale = previous is None or (time.time() - previous.at) > SWEEP_EVERY
                if stale and await engine.available():
                    models = await engine.installed_models()
                    judge = next((m for m in models
                                  if "9b" in m.lower() or "8b" in m.lower()),
                                 models[0] if models else "")
                    if judge:
                        await discover.scan(engine, judge=judge, limit=30)
            except asyncio.CancelledError:
                raise
            except Exception:                                   # noqa: BLE001
                pass                        # a failed sweep must not kill the loop
            try:
                # Capability gaps nobody has scanned for yet. Unattended, this
                # is a metadata-only scan - candidates recorded, nothing
                # downloaded, nothing run. The full stage-benchmark-promote
                # pipeline runs unattended ONLY under autonomous_promotion=1,
                # the sandbox-context flag that ships off; everywhere else
                # staging and approval stay deliberate CLI acts.
                from forge.routing import discovery as gap_discovery
                store = RoutingStore()
                autonomous = store.config().get("autonomous_promotion", 0) == 1
                for task_type in store.unscanned_gap_task_types():
                    if autonomous and await engine.available():
                        await gap_discovery.pipeline(store, task_type,
                                                     engine.chat, engine)
                    else:
                        await gap_discovery.scan(store, task_type)
            except asyncio.CancelledError:
                raise
            except Exception:                                   # noqa: BLE001
                pass
            await asyncio.sleep(1800)

    # ------------------------------------------------------------- status --
    @app.get("/api/status")
    async def status() -> dict:
        claude = {"available": claude_code.available(),
                  "models": claude_code.catalogue()}
        kimi = {"available": kimimod.available(),
                "models": kimimod.catalogue() if kimimod.available() else []}
        if not await engine.available():
            return {"ready": False, "claude": claude, "kimi": kimi, "models": [],
                    "message": "Ollama is not running. Start it and refresh."}
        models = await engine.installed_models()
        detail = []
        for m in models:
            try:
                info = await engine.info(m)
                detail.append({"name": m, "context": info.max_context,
                               "capabilities": sorted(info.capabilities)})
            except Exception:
                detail.append({"name": m, "context": 0, "capabilities": []})
        return {"ready": True, "models": detail, "claude": claude, "kimi": kimi,
                "agents": [{"name": n, "description": a.description,
                            "tools": a.default_tools}
                           for n, a in library.load_agents()[0].items()],
                "tools": build_registry(Path(".")).names()}

    # ---------------------------------------------------------- workflows --
    @app.get("/api/workflows")
    async def list_workflows() -> list[dict]:
        out = []
        for p in sorted(WORKFLOWS.glob("*.yaml")):
            entry: dict[str, Any] = {"id": p.stem, "file": p.name}
            try:
                wf = load(p)
                entry.update(name=wf.name, description=wf.description,
                             nodes=len(wf.nodes), inputs=wf.inputs,
                             triggers=wf.triggers, ok=True)
            except WorkflowError as e:
                entry.update(name=p.stem, description="", nodes=0, inputs={},
                             triggers=[], ok=False, error=str(e))
            out.append(entry)
        return out

    @app.get("/api/workflows/{wid}")
    async def get_workflow(wid: str) -> dict:
        p = _workflow_path(wid)
        if not p.exists():
            raise HTTPException(404, "No such workflow.")
        result: dict[str, Any] = {"id": wid, "source": p.read_text(encoding="utf-8")}
        try:
            wf = load(p)
            result["graph"] = wf.to_dict()
            result["ok"] = True
        except WorkflowError as e:
            result["ok"] = False
            result["error"] = str(e)
        return result

    @app.put("/api/workflows/{wid}")
    async def save_workflow(wid: str, payload: dict) -> dict:
        p = _workflow_path(wid)
        source = payload.get("source", "")
        # Validate before writing, so a broken save cannot replace a good file.
        tmp = p.with_suffix(".yaml.checking")
        tmp.write_text(source, encoding="utf-8")
        try:
            wf = load(tmp)
        except WorkflowError as e:
            tmp.unlink(missing_ok=True)
            return {"ok": False, "error": str(e)}
        finally:
            tmp.unlink(missing_ok=True)
        p.write_text(source, encoding="utf-8")
        return {"ok": True, "graph": wf.to_dict()}

    def _workflow_path(wid: str) -> Path:
        safe = "".join(c for c in wid if c.isalnum() or c in "-_")
        if not safe:
            raise HTTPException(400, "Bad workflow name.")
        return WORKFLOWS / f"{safe}.yaml"

    # --------------------------------------------------------------- runs --
    @app.get("/api/runs")
    async def list_runs() -> list[dict]:
        out = []
        for d in sorted(RUNS.iterdir(), reverse=True)[:60]:
            if not d.is_dir():
                continue
            state_file = d / "state.json"
            entry = {"id": d.name, "status": "interrupted", "workflow": "?"}
            if state_file.exists():
                try:
                    saved = json.loads(state_file.read_text(encoding="utf-8"))
                    entry.update(status=saved.get("status", "?"),
                                 workflow=saved.get("workflow", "?"),
                                 workflow_id=saved.get("workflow_id", ""),
                                 tokens_in=saved.get("tokens_in", 0),
                                 tokens_out=saved.get("tokens_out", 0),
                                 resumed=saved.get("resumed", 0))
                except Exception:
                    pass
            # A run marked "running" that no live task owns is not running: its
            # process went away without writing an ending. Say so, rather than
            # showing a spinner that will never stop.
            if d.name in live:
                entry["status"] = "running"
            elif entry["status"] == "running":
                entry["status"] = "interrupted"
            entry["resumable"] = (entry["status"] in ("interrupted", "failed", "stopped")
                                  and bool(entry.get("workflow_id")))
            marker = d / "workspace.txt"
            if marker.exists():
                try:
                    entry["workspace"] = marker.read_text(encoding="utf-8").strip()
                except OSError:
                    pass
            out.append(entry)
        return out

    @app.post("/api/runs")
    async def start_run(payload: dict) -> dict:
        wid = payload.get("workflow", "")
        p = _workflow_path(wid)
        if not p.exists():
            raise HTTPException(404, "No such workflow.")
        try:
            wf = load(p)
        except WorkflowError as e:
            raise HTTPException(400, str(e))

        if not await engine.available():
            raise HTTPException(503, "Ollama is not running.")
        models = await engine.installed_models()
        model = payload.get("model") or ""
        router = None
        if model == "auto":
            # Per-step capability routing instead of one model for the run.
            router = await _build_router()
            model = ""
        elif model not in models:
            model = next((m for m in models if "qwen3" in m.lower()), models[0])

        run_id = time.strftime("%Y%m%d-%H%M%S")
        while (RUNS / run_id).exists():
            run_id += "a"
        run_dir = RUNS / run_id
        workspace = run_dir / "workspace"
        # A run can be pointed at a real folder. The path is recorded in the run
        # dir so the file browser, resume and the state on disk all agree where
        # it was, instead of each re-deriving it and drifting apart.
        chosen = str(payload.get("workspace") or "").strip()
        if chosen:
            candidate = Path(chosen).expanduser()
            if not candidate.is_dir():
                raise HTTPException(400, f"{candidate} is not a folder.")
            workspace = candidate.resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "workspace.txt").write_text(str(workspace), encoding="utf-8")

        runner = Runner(
            wf, engine=engine, tools=build_registry(workspace),
            workspace=workspace, run_dir=run_dir, default_model=model,
            context_window=int(payload.get("context") or 16384),
            inputs=payload.get("inputs") or {},
            workflow_id=wid,
            router=router,
        )

        async def go() -> None:
            try:
                await runner.run()
            finally:
                live.pop(run_id, None)

        library.record_run(wid, payload.get("inputs") or {}, model)
        if payload.get("preset"):
            library.touch_preset(str(payload["preset"]))

        task = asyncio.create_task(go())
        live[run_id] = Live(run_id, runner, task)
        # Check if workspace is the scratch folder under ~/.forge
        scratch_marker = HOME / "scratch"
        is_scratch = str(workspace).startswith(str(scratch_marker))
        return {"id": run_id, "model": model, "workflow": wf.name,
                "workspace": str(workspace), "scratch": is_scratch}

    @app.post("/api/runs/{run_id}/resume")
    async def resume_run(run_id: str) -> dict:
        """Continue a run that stopped before it finished.

        The workspace is the one the run already built, so files written by
        steps that succeeded are still there and are not done twice.
        """
        if run_id in live:
            raise HTTPException(409, "That run is still going.")
        d = _run_dir(run_id)
        state_file = d / "state.json"
        if not state_file.exists():
            raise HTTPException(400, "That run stopped before it recorded any "
                                     "state, so there is nothing to resume from.")
        try:
            saved = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            raise HTTPException(400, "That run's saved state is unreadable.")
        if saved.get("status") == "done":
            raise HTTPException(400, "That run already finished.")

        wid = saved.get("workflow_id") or ""
        p = _workflow_path(wid) if wid else None
        if p is None or not p.exists():
            raise HTTPException(400, "The workflow this run came from is gone, "
                                     "so it cannot be resumed.")
        try:
            wf = load(p)
        except WorkflowError as e:
            raise HTTPException(400, f"That workflow no longer loads: {e}")

        if not await engine.available():
            raise HTTPException(503, "Ollama is not running.")
        models = await engine.installed_models()
        model = saved.get("model") or ""
        router = None
        if not model:
            # An empty saved model means the run was capability-routed;
            # resume it the same way rather than pinning a model it never had.
            router = await _build_router()
        elif model not in models:
            model = next((m for m in models if "qwen3" in m.lower()), models[0])

        workspace = _workspace_of(d)
        runner = Runner(
            wf, engine=engine, tools=build_registry(workspace),
            workspace=workspace, run_dir=d, default_model=model,
            context_window=int(saved.get("context_window") or 16384),
            inputs=saved.get("inputs") or {},
            workflow_id=wid,
            router=router,
        )
        runner.restore(saved)
        remaining = [n.id for n in wf.nodes if n.status == "pending"]
        if not remaining:
            raise HTTPException(400, "Every step in that run already finished.")

        async def go() -> None:
            try:
                await runner.run()
            finally:
                live.pop(run_id, None)

        task = asyncio.create_task(go())
        live[run_id] = Live(run_id, runner, task)
        return {"id": run_id, "model": model, "workflow": wf.name,
                "resuming": remaining, "attempt": runner.state.resumed + 1}

    @app.post("/api/runs/{run_id}/stop")
    async def stop_run(run_id: str) -> dict:
        entry = live.get(run_id)
        if not entry:
            return {"ok": False, "message": "That run is not active."}
        entry.runner.stop()
        return {"ok": True}

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict:
        d = _run_dir(run_id)
        state_file = d / "state.json"
        state = {}
        if state_file.exists():
            try:
                state = json.loads(state_file.read_text(encoding="utf-8"))
            except Exception:
                state = {}
        active = run_id in live
        if not active and state.get("status") == "running":
            state["status"] = "interrupted"
        return {"id": run_id, "active": active, "state": state,
                "resumable": (not active
                              and state.get("status") in ("interrupted", "failed",
                                                          "stopped")
                              and bool(state.get("workflow_id")))}

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, since: int = 0) -> StreamingResponse:
        d = _run_dir(run_id)
        entry = live.get(run_id)

        async def stream() -> AsyncIterator[str]:
            # Replay from disk first, so a browser opened late sees everything.
            log_path = d / "events.jsonl"
            last = since
            if log_path.exists():
                for line in log_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("seq", 0) > last:
                        last = event["seq"]
                        yield f"data: {json.dumps(event)}\n\n"
            if entry is None:
                yield "event: closed\ndata: {}\n\n"
                return
            queue = entry.runner.log.subscribe()
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if event.get("seq", 0) <= last:
                        continue
                    last = event["seq"]
                    yield f"data: {json.dumps(event)}\n\n"
                    if event["kind"] == "run.end":
                        break
            finally:
                entry.runner.log.unsubscribe(queue)
            yield "event: closed\ndata: {}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.get("/api/runs/{run_id}/children")
    async def run_children(run_id: str) -> list[dict]:
        """The durable delegation registry for one run."""
        from forge.delegation import ChildStore
        store = ChildStore()
        try:
            return store.for_parent(run_id)
        finally:
            store.close()

    @app.get("/api/runs/{run_id}/files")
    async def run_files(run_id: str) -> list[dict]:
        ws = _workspace_of(_run_dir(run_id))
        if not ws.exists():
            return []
        skip = {"__pycache__", ".pytest_cache", "node_modules", ".git"}
        out = []
        for p in sorted(ws.rglob("*")):
            if any(part in skip for part in p.parts):
                continue
            if p.is_file():
                out.append({"path": p.relative_to(ws).as_posix(),
                            "bytes": p.stat().st_size})
        return out[:500]

    @app.get("/api/runs/{run_id}/file")
    async def run_file(run_id: str, path: str) -> dict:
        ws = _workspace_of(_run_dir(run_id)).resolve()
        target = (ws / path).resolve()
        if ws not in target.parents:
            raise HTTPException(400, "Outside the workspace.")
        if not target.exists() or not target.is_file():
            raise HTTPException(404, "No such file.")
        if target.stat().st_size > 400_000:
            raise HTTPException(413, "That file is too large to show.")
        return {"path": path,
                "content": target.read_text(encoding="utf-8", errors="replace")}

    def _workspace_of(d: Path) -> Path:
        """Where this run's files actually are.

        A run either has its own scratch folder or was pointed at a real one;
        the marker decides which, so nothing has to guess.
        """
        marker = d / "workspace.txt"
        if marker.exists():
            try:
                p = Path(marker.read_text(encoding="utf-8").strip())
                if p.is_dir():
                    return p.resolve()
            except OSError:
                pass
        return d / "workspace"

    def _run_dir(run_id: str) -> Path:
        safe = "".join(c for c in run_id if c.isalnum() or c in "-_")
        d = RUNS / safe
        if not d.exists():
            raise HTTPException(404, "No such run.")
        return d

    # --------------------------------------------------------------- ask --
    @app.get("/api/chats")
    async def chats() -> list[dict]:
        return chatmod.list_chats()

    @app.post("/api/chats")
    async def chat_new(payload: dict) -> dict:
        c = chatmod.new_chat(model=payload.get("model", ""),
                             think=bool(payload.get("think")))
        chatmod.save(c)
        return c.to_dict()

    @app.get("/api/chats/{cid}")
    async def chat_get(cid: str) -> dict:
        c = chatmod.load(cid)
        if c is None:
            raise HTTPException(404, "No such chat.")
        return c.to_dict()

    @app.patch("/api/chats/{cid}")
    async def chat_patch(cid: str, payload: dict) -> dict:
        c = chatmod.load(cid)
        if c is None:
            raise HTTPException(404, "No such chat.")
        if "model" in payload:
            c.model = payload["model"]
        if "think" in payload:
            c.think = bool(payload["think"])
        if "title" in payload:
            c.title = str(payload["title"])[:80]
        if "workspace" in payload:
            raw = payload["workspace"]
            if not isinstance(raw, str):
                raise HTTPException(400, "workspace must be a folder path.")
            # Validated here, before anything is saved, so the tool jail is
            # never built on a folder that does not exist. An empty string
            # points the chat back at its own scratch folder.
            try:
                chatmod.set_workspace(c, raw)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
        chatmod.save(c)
        return c.to_dict()

    @app.delete("/api/chats/{cid}")
    async def chat_delete(cid: str) -> dict:
        # A chat's tools run under its id, so that is what its processes and
        # its browser page are filed under. Once the chat is gone no later
        # turn can stop them, so they go first.
        await procs.reap(cid)
        await MANAGER.close_page(cid)
        chatmod.delete(cid)
        return {"ok": True}

    @app.post("/api/chats/{cid}/send")
    async def chat_send(cid: str, payload: dict) -> StreamingResponse:
        c = chatmod.load(cid)
        if c is None:
            raise HTTPException(404, "No such chat.")
        text = (payload.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "Say something first.")

        model = payload.get("model") or c.model
        if claude_code.is_claude(model) or kimimod.is_kimi(model):
            # Ollama is irrelevant to this turn, so its being down must not
            # block it - the point of several engines is that one can be out.
            if claude_code.is_claude(model) and not claude_code.available():
                raise HTTPException(503, "Claude Code is not installed on this "
                                         "machine.")
            if kimimod.is_kimi(model) and not kimimod.available():
                raise HTTPException(503, "Kimi Code is not installed on this "
                                         "machine.")
        else:
            if not await engine.available():
                raise HTTPException(503, "Ollama is not running.")
            models = await engine.installed_models()
            if model not in models:
                model = next((m for m in models if "qwen3" in m.lower()), models[0])
        c.model = model
        if "think" in payload:
            c.think = bool(payload["think"])
        use_tools = payload.get("tools", True)
        ctx_window = int(payload.get("context") or 16384)

        workspace = HOME / "ask" / c.id
        workspace.mkdir(parents=True, exist_ok=True)
        registry = build_registry(workspace)
        tool_names = ["read_file", "search", "write_file", "edit_file",
                      "list_files", "run_command", "http_request",
                      "remember", "fetch_stored_result", "peer_send",
                      "browser_open", "browser_shot", "browser_click",
                      "browser_fill", "browser_close", "process_start",
                      "process_output", "process_stop"]
        # MCP tool names are server.tool and come from the user's config, so
        # they cannot be listed above. Every configured server's tools are
        # already in the registry; offer them all.
        tool_names += [n for n in registry.names()
                       if isinstance(registry.get(n), mcp.MCPTool)]
        tools = registry.subset(tool_names) if use_tools else []

        async def stream() -> AsyncIterator[str]:
            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def on_text(t: str) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, ("text", {"t": t}))

            async def on_event(kind: str, data: dict) -> None:
                await queue.put((kind, data))

            tool_ctx = ToolContext(workspace=workspace, run_id=c.id)

            async def work() -> None:
                try:
                    # The chat's processes are deliberately not reaped when
                    # this turn ends. "Start the app so I can look at it" only
                    # works if the server outlives the turn that started it;
                    # later turns manage it with process_output and
                    # process_stop, and server shutdown reaps it.
                    msg = await chatmod.send(
                        c, text, engine, tools, tool_ctx, model=model,
                        context_window=ctx_window, on_text=on_text,
                        on_event=on_event)
                    await queue.put(("done", {"tools": msg.tools,
                                              "title": c.title,
                                              "compactions": c.compactions,
                                              "engine": msg.engine,
                                              "model": msg.model,
                                              "cost": round(msg.cost, 4)}))
                except Exception as e:                          # noqa: BLE001
                    await queue.put(("error", {"message": str(e)}))
                finally:
                    await queue.put(("end", {}))

            task = asyncio.create_task(work())
            try:
                while True:
                    kind, data = await queue.get()
                    if kind == "end":
                        break
                    yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
            finally:
                task.cancel()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------ models --
    @app.get("/api/hardware")
    async def hardware() -> dict:
        return hub.hardware().to_dict()

    @app.get("/api/discover")
    async def discover_get() -> dict:
        """The last scan, whenever it happened. Never blocks on a new one."""
        found = discover.load()
        if found is None:
            return {"at": 0, "models": [], "hardware": hub.hardware().to_dict(),
                    "judged_by": "", "error": ""}
        return found.to_dict()

    @app.post("/api/discover")
    async def discover_run(payload: dict) -> dict:
        judge = str(payload.get("judge") or "")
        if judge and claude_code.is_claude(judge) and not claude_code.available():
            raise HTTPException(400, "Claude Code is not installed on this machine.")
        if judge and kimimod.is_kimi(judge) and not kimimod.available():
            raise HTTPException(400, "Kimi Code is not installed on this machine.")
        found = await discover.scan(
            engine, judge=judge,
            limit=min(int(payload.get("limit") or 24), 60),
            query=str(payload.get("query") or ""),
            sort=str(payload.get("sort") or "trendingScore"))
        return found.to_dict()

    @app.get("/api/profile")
    async def profile_get(rebuild: bool = False) -> dict:
        p = profiles.build() if rebuild else profiles.get()
        if rebuild:
            profiles.save(p)
        return {"profile": p.to_dict(), "text": p.as_text(),
                "purpose": discover.purpose()}

    @app.post("/api/profile/purpose")
    async def profile_purpose(payload: dict) -> dict:
        text = str(payload.get("purpose") or "").strip()
        discover.PURPOSE_FILE.parent.mkdir(parents=True, exist_ok=True)
        discover.PURPOSE_FILE.write_text(text, encoding="utf-8")
        return {"ok": True, "purpose": discover.purpose()}

    @app.post("/api/models/pull")
    async def model_pull(payload: dict) -> StreamingResponse:
        name = str(payload.get("name") or "")
        if not pull.is_safe(name):
            raise HTTPException(400, "That is not a valid model name.")

        async def stream() -> AsyncIterator[str]:
            queue: asyncio.Queue = asyncio.Queue()

            async def on_progress(data: dict) -> None:
                await queue.put(("progress", data))

            async def work() -> None:
                try:
                    outcome = await pull.pull(name, on_progress=on_progress)
                    await queue.put(("done", {"ok": outcome.ok,
                                              "message": outcome.message}))
                except Exception as e:                          # noqa: BLE001
                    await queue.put(("done", {"ok": False, "message": str(e)}))
                finally:
                    await queue.put(("end", {}))

            task = asyncio.create_task(work())
            try:
                while True:
                    kind, data = await queue.get()
                    if kind == "end":
                        break
                    yield sse(kind, data)
            finally:
                task.cancel()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.post("/api/models/remove")
    async def model_remove(payload: dict) -> dict:
        outcome = await pull.remove(str(payload.get("name") or ""))
        if not outcome.ok:
            raise HTTPException(400, outcome.message)
        return {"ok": True, "message": outcome.message}

    # ------------------------------------------------------------ library --
    @app.get("/api/templates")
    async def templates() -> list[dict]:
        return [{"id": t.id, "name": t.name, "description": t.description,
                 "category": t.category, "nodes": t.nodes}
                for t in library.load_templates()]

    @app.post("/api/workflows/from-template")
    async def from_template(payload: dict) -> dict:
        tid = payload.get("template", "")
        template = next((t for t in library.load_templates() if t.id == tid), None)
        if template is None:
            raise HTTPException(404, "No such template.")
        wid = payload.get("id") or tid
        path = _workflow_path(wid)
        n = 2
        while path.exists():
            path = _workflow_path(f"{wid}-{n}")
            n += 1
        path.write_text(template.source, encoding="utf-8")
        return {"id": path.stem}

    @app.get("/api/agents")
    async def agents_list() -> dict:
        loaded, problems = library.load_agents()
        return {"agents": [{"name": n, "description": a.description,
                            "prompt": a.prompt, "temperature": a.temperature,
                            "model": a.model, "tools": a.default_tools,
                            "builtin": not (Path("agents") / f"{n}.yaml").exists()}
                           for n, a in loaded.items()],
                "problems": problems}

    @app.post("/api/agents")
    async def agent_save(payload: dict) -> dict:
        name = str(payload.get("name") or "").strip()
        if not name:
            raise HTTPException(400, "An agent needs a name.")
        if not str(payload.get("prompt") or "").strip():
            raise HTTPException(400, "An agent needs a prompt.")
        path = library.save_agent(name, payload)
        return {"ok": True, "file": path.name}

    @app.get("/api/presets")
    async def presets(workflow: str = "") -> list[dict]:
        return [vars(p) for p in library.load_presets(workflow or None)]

    @app.post("/api/presets")
    async def preset_save(payload: dict) -> dict:
        p = library.save_preset(payload.get("workflow", ""),
                                payload.get("name", "Preset"),
                                payload.get("inputs") or {},
                                payload.get("model", ""))
        return vars(p)

    @app.delete("/api/presets/{pid}")
    async def preset_delete(pid: str) -> dict:
        library.delete_preset(pid)
        return {"ok": True}

    @app.get("/api/usage")
    async def usage() -> dict:
        counts = library.all_usage()
        return {w: {"count": v.get("count", 0), "last": v.get("last", 0)}
                for w, v in counts.items()}

    @app.get("/api/suggestion/{wid}")
    async def suggestion(wid: str) -> dict:
        return library.suggestion_for(wid) or {}

    # --------------------------------------------------------------- jobs --
    @app.get("/api/jobs")
    async def jobs_list() -> list[dict]:
        store = jobsmod.JobStore()
        try:
            out = []
            for job in store.jobs():
                recent = store.runs(job["job_id"], limit=1)
                job["last_status"] = recent[0]["status"] if recent else ""
                out.append(job)
            return out
        finally:
            store.close()

    @app.post("/api/jobs")
    async def jobs_create(payload: dict) -> dict:
        store = jobsmod.JobStore()
        try:
            every = payload.get("every")
            job_id = store.add(
                name=str(payload.get("name") or "job"),
                workflow_id=str(payload.get("workflow") or ""),
                inputs=payload.get("inputs") or {},
                model=str(payload.get("model") or ""),
                every_seconds=(jobsmod.parse_every(str(every)) if every
                               else None),
                at_time=str(payload["at"]) if payload.get("at") else None,
                continuity=bool(payload.get("continuity")),
                monitor=bool(payload.get("monitor")))
        except ValueError as e:
            raise HTTPException(400, str(e))
        finally:
            store.close()
        return {"ok": True, "job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    async def jobs_detail(job_id: str) -> dict:
        store = jobsmod.JobStore()
        try:
            job = store.get(job_id)
            if job is None:
                raise HTTPException(404, "No such job.")
            job["runs"] = store.runs(job_id)
            return job
        finally:
            store.close()

    @app.post("/api/jobs/{job_id}/run")
    async def jobs_run_now(job_id: str) -> dict:
        store = jobsmod.JobStore()
        try:
            job = store.get(job_id)
            if job is None:
                raise HTTPException(404, "No such job.")
            return await jobsmod.execute(store, job, engine)
        finally:
            store.close()

    @app.patch("/api/jobs/{job_id}")
    async def jobs_patch(job_id: str, payload: dict) -> dict:
        store = jobsmod.JobStore()
        try:
            if "enabled" in payload:
                store.set_enabled(job_id, bool(payload["enabled"]))
            return {"ok": True}
        except KeyError:
            raise HTTPException(404, "No such job.")
        finally:
            store.close()

    @app.delete("/api/jobs/{job_id}")
    async def jobs_delete(job_id: str) -> dict:
        store = jobsmod.JobStore()
        try:
            store.remove(job_id)
            return {"ok": True}
        except KeyError:
            raise HTTPException(404, "No such job.")
        finally:
            store.close()

    # -------------------------------------------------------------- peers --
    @app.get("/api/peers")
    async def peers_handles() -> list[dict]:
        """Every agent handle that has sent or received, read-only."""
        from forge.peers import PeerStore
        store = PeerStore()
        try:
            return store.handles()
        finally:
            store.close()

    @app.get("/api/peers/{agent}")
    async def peers_thread(agent: str) -> list[dict]:
        from forge.peers import PeerStore
        store = PeerStore()
        try:
            return store.thread(agent)
        finally:
            store.close()

    # ---------------------------------------------------------- approvals --
    @app.get("/api/approvals")
    async def approvals_open() -> list[dict]:
        """Open agent proposals against protected files. `proposed` is left
        out: the diff is the readable form, and approval applies the stored
        content."""
        store = ApprovalStore()
        try:
            return [{k: v for k, v in row.items() if k != "proposed"}
                    for row in store.pending()]
        finally:
            store.close()

    @app.post("/api/approvals/{write_id}")
    async def approvals_decide(write_id: str, payload: dict) -> dict:
        decision = str(payload.get("decision") or "")
        if decision not in ("approve", "reject"):
            raise HTTPException(400, "decision must be approve or reject.")
        note = str(payload.get("note") or "")
        store = ApprovalStore()
        try:
            if decision == "approve":
                target = store.approve(write_id, decided_by="ui", note=note)
                return {"ok": True, "applied": str(target)}
            store.reject(write_id, decided_by="ui", note=note)
            return {"ok": True, "applied": ""}
        except KeyError as e:
            raise HTTPException(404, str(e.args[0]))
        finally:
            store.close()

    # ------------------------------------------------------------- static --
    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app