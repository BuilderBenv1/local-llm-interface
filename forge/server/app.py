"""The local web server: authoring, running, and watching workflows.

Binds to 127.0.0.1. Runs execute as background tasks and stream their event log
over SSE, so the browser can be closed and reopened mid-run without losing
anything - the log on disk is the source of truth and is replayed on connect.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from forge import chat as chatmod
from forge import claude_code
from forge import kimi as kimimod
from forge import discover, hub, profile as profiles, pull
from forge import ledger, library
from forge.ledger import db as ledger_db, reports, savings
from forge.harness.graph import WorkflowError, load
from forge.harness.runner import Runner
from forge.llm import Engine
from forge.routing import Router, RoutingStore
from forge.routing import seed as routing_seed
from forge.tools.base import ToolContext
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
    app = FastAPI(title="Forge", docs_url=None, redoc_url=None)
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

    @app.on_event("startup")
    async def _startup() -> None:
        app.state.sweeper = asyncio.create_task(_sweep())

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

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        task = getattr(app.state, "sweeper", None)
        if task:
            task.cancel()
        for entry in live.values():
            entry.runner.stop()
        await engine.aclose()
        await asyncio.to_thread(ledger.flush)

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
        return {"id": run_id, "model": model, "workflow": wf.name}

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

        workspace = d / "workspace"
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

    @app.get("/api/runs/{run_id}/files")
    async def run_files(run_id: str) -> list[dict]:
        ws = _run_dir(run_id) / "workspace"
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
        ws = (_run_dir(run_id) / "workspace").resolve()
        target = (ws / path).resolve()
        if ws not in target.parents:
            raise HTTPException(400, "Outside the workspace.")
        if not target.exists() or not target.is_file():
            raise HTTPException(404, "No such file.")
        if target.stat().st_size > 400_000:
            raise HTTPException(413, "That file is too large to show.")
        return {"path": path,
                "content": target.read_text(encoding="utf-8", errors="replace")}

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
        chatmod.save(c)
        return c.to_dict()

    @app.delete("/api/chats/{cid}")
    async def chat_delete(cid: str) -> dict:
        chatmod.delete(cid)
        return {"ok": True}

    @app.post("/api/chats/{cid}/send")
    async def chat_send(cid: str, payload: dict) -> StreamingResponse:
        c = chatmod.load(cid)
        if c is None:
            raise HTTPException(404, "No such chat.")
        text = (payload.get("text") or "").strip()
        # Regenerate re-asks the last question; the answer it replaces is
        # recorded as retried in the ledger.
        regen = bool(payload.get("regenerate"))
        if regen and chatmod.last_answer(c) is None:
            raise HTTPException(400, "There is no answer to regenerate.")
        if not text and not regen:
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
        tool_names = ["read_file", "write_file", "edit_file",
                      "list_files", "run_command", "http_request"]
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
                    kw = dict(model=model, context_window=ctx_window,
                              on_text=on_text, on_event=on_event)
                    msg = await (chatmod.regenerate(c, engine, tools, tool_ctx, **kw)
                                 if regen else
                                 chatmod.send(c, text, engine, tools, tool_ctx, **kw))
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

    # ------------------------------------------------------------ ledger --
    @app.get("/api/ledger/health")
    async def ledger_health() -> dict:
        return ledger.health()

    async def _ledger_read(fn):
        """Run a read against the ledger off the event loop. Flushes first so
        what was just done is in it - these are report endpoints, never on a
        model call's path."""
        def go():
            ledger.flush()
            db = ledger_db.connect(ledger.health()["path"])
            try:
                ledger_db.migrate(db)
                return fn(db)
            finally:
                db.close()
        try:
            return await asyncio.to_thread(go)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/ledger/executions")
    async def ledger_executions(session: str = "", limit: int = 100) -> list[dict]:
        """The raw ledger, newest first."""
        def read(db):
            sql, args = "SELECT * FROM executions", ()
            if session:
                sql, args = sql + " WHERE session_id = ?", (session,)
            rows = db.execute(sql + " ORDER BY created_at DESC LIMIT ?",
                              (*args, max(1, min(limit, 1000)))).fetchall()
            return [dict(r) for r in rows]
        return await _ledger_read(read)

    @app.get("/api/ledger/tasks")
    async def ledger_tasks(start: str = "", end: str = "", task_type: str = "",
                           route: str = "", session: str = "",
                           limit: int = 200) -> list[dict]:
        """Cost per task: one row per root execution and its descendants."""
        return await _ledger_read(lambda db: reports.tasks(
            db, start or None, end or None, task_type=task_type or None,
            route=route or None, session_id=session or None,
            limit=max(1, min(limit, 5000))))

    @app.get("/api/ledger/summary")
    async def ledger_summary(start: str = "", end: str = "", by: str = "task_type",
                             task_type: str = "") -> dict:
        """Median and p90 cost per task, acceptance and escalation rates,
        grouped by task type or by route over a date range (default 30 days)."""
        return await _ledger_read(lambda db: reports.summary(
            db, start or None, end or None, by=by, task_type=task_type or None))

    # ----------------------------------------------------------- savings --
    @app.get("/api/ledger/baselines")
    async def ledger_baselines(all: bool = False) -> list[dict]:
        def read(db):
            out = savings.baselines(db, include_retired=all)
            for b in out:
                b["describe"] = savings.describe(b)
            return out
        return await _ledger_read(read)

    @app.post("/api/ledger/baselines")
    async def ledger_pin(payload: dict) -> dict:
        return await _ledger_read(lambda db: savings.pin(
            db, task_type=str(payload.get("task_type") or ""),
            kind=str(payload.get("kind") or ""), model=str(payload.get("model") or ""),
            period_start=str(payload.get("period_start") or ""),
            period_end=str(payload.get("period_end") or ""),
            note=str(payload.get("note") or "")))

    @app.delete("/api/ledger/baselines/{task_type}")
    async def ledger_unpin(task_type: str) -> dict:
        await _ledger_read(lambda db: savings.unpin(db, task_type))
        return {"ok": True}

    @app.get("/api/ledger/rates")
    async def ledger_rates() -> dict:
        return {"as_of": savings.rates_as_of(), "rates": savings.rate_card()}

    @app.get("/api/ledger/savings")
    async def ledger_savings(start: str = "", end: str = "", task_types: str = "",
                             format: str = "json"):
        """The savings report. format=csv or md downloads it; json feeds the UI.
        Every saving carries the acceptance rate it was achieved at."""
        types = [t.strip() for t in task_types.split(",") if t.strip()] or None
        rep = await _ledger_read(lambda db: savings.report(db, start or None,
                                                           end or None, types))
        name = f"forge-savings-{rep['start']}-to-{rep['end']}"
        if format == "csv":
            return Response(savings.to_csv(rep), media_type="text/csv",
                            headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})
        if format == "md":
            return Response(savings.to_markdown(rep), media_type="text/markdown",
                            headers={"Content-Disposition": f'attachment; filename="{name}.md"'})
        return rep

    @app.get("/api/usage")
    async def usage() -> dict:
        counts = library.all_usage()
        return {w: {"count": v.get("count", 0), "last": v.get("last", 0)}
                for w, v in counts.items()}

    @app.get("/api/suggestion/{wid}")
    async def suggestion(wid: str) -> dict:
        return library.suggestion_for(wid) or {}

    # ------------------------------------------------------------- static --
    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
