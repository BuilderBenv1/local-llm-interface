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
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from forge import library
from forge.harness.graph import WorkflowError, load
from forge.harness.runner import Runner
from forge.llm import Engine
from forge.tools.registry import build_registry

STATIC = Path(__file__).parent / "static"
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

    RUNS.mkdir(parents=True, exist_ok=True)
    WORKFLOWS.mkdir(parents=True, exist_ok=True)

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        for entry in live.values():
            entry.runner.stop()
        await engine.aclose()

    # ------------------------------------------------------------- status --
    @app.get("/api/status")
    async def status() -> dict:
        if not await engine.available():
            return {"ready": False,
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
        return {"ready": True, "models": detail,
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
            entry = {"id": d.name, "status": "running", "workflow": "?"}
            if state_file.exists():
                try:
                    saved = json.loads(state_file.read_text(encoding="utf-8"))
                    entry.update(status=saved.get("status", "?"),
                                 workflow=saved.get("workflow", "?"),
                                 tokens_in=saved.get("tokens_in", 0),
                                 tokens_out=saved.get("tokens_out", 0))
                except Exception:
                    pass
            if d.name in live:
                entry["status"] = "running"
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
        if model not in models:
            model = next((m for m in models if m.startswith("qwen3")), models[0])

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
        return {"id": run_id, "active": run_id in live, "state": state}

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

    # ------------------------------------------------------------- static --
    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
