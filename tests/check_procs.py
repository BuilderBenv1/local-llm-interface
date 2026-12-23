"""Process checks. No model, no network, no GPU - runs in under a second."""
import asyncio
import socket
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from forge import chat as chatmod
from forge.server.app import create_app
from forge.tools import procs
from forge.tools.base import ToolContext
from forge.tools.registry import build_registry

fails = 0


def check(label, ok, extra=""):
    global fails
    if not ok:
        fails += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {label:26} {extra}")


async def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        ws = Path(d)
        reg = build_registry(ws)
        tools = {t.spec.name: t for t in reg.subset(
            ["process_start", "process_output", "process_stop"])}
        ctx = ToolContext(workspace=ws, run_id="t")

        # Unbuffered and long-lived, so the read below has something to find.
        r = await tools["process_start"].run(
            {"name": "p",
             "command": 'python -u -c "print(1); import time; time.sleep(3)"'}, ctx)
        check("process started", r.ok, r.error or "")

        seen = r.output or ""
        for _ in range(30):
            if "1" in seen:
                break
            await asyncio.sleep(0.1)
            r = await tools["process_output"].run({"name": "p"}, ctx)
            seen += r.output or ""
        check("output contains 1", "1" in seen, repr(seen)[:80])

        r = await tools["process_stop"].run({"name": "p"}, ctx)
        check("process stopped", r.ok, r.error or "")

        r = await tools["process_stop"].run({"name": "p"}, ctx)
        check("second stop handled", r.ok or bool(r.error), repr(r.error)[:80])

        r = await tools["process_output"].run({"name": "nope"}, ctx)
        check("unknown name refused", not r.ok, repr(r.error)[:80])

        # cwd is jailed like every other tool path: outside the workspace and
        # missing folders are refused, and nothing is started for either.
        quick = f'"{sys.executable}" -c "print(1)"'
        for label, cwd in (("cwd outside refused", ".."),
                           ("absolute cwd refused", str(ws.parent)),
                           ("missing cwd refused", "no-such-folder")):
            r = await tools["process_start"].run(
                {"name": "jail", "command": quick, "cwd": cwd}, ctx)
            check(label, not r.ok and "jail" not in procs._running_procs,
                  repr(r.error)[:80])

        # The run_command leash: allowlisted programs run by exec, anything
        # else is refused, and a pipeline needs shell: true.
        r = await tools["process_start"].run(
            {"name": "ok", "command": f'"{sys.executable}" -u -c "print(42)"'},
            ctx)
        check("allowed runs by exec",
              r.ok and r.data.get("shell") is False and "42" in r.output,
              repr(r.output or r.error)[:80])
        await tools["process_stop"].run({"name": "ok"}, ctx)

        r = await tools["process_start"].run(
            {"name": "bad", "command": "whoami"}, ctx)
        check("disallowed refused",
              not r.ok and "not an allowed command" in r.error
              and "bad" not in procs._running_procs, repr(r.error)[:80])

        pipeline = (f'"{sys.executable}" -c "print(chr(98)); print(chr(97))"'
                    f' | sort')
        r = await tools["process_start"].run(
            {"name": "pipe", "command": pipeline}, ctx)
        check("pipeline without shell refused",
              not r.ok and "shell: true" in r.error, repr(r.error)[:80])
        r = await tools["process_start"].run(
            {"name": "pipe", "command": pipeline, "shell": True}, ctx)
        out = (r.output or "").split()
        check("shell: true runs pipeline",
              r.ok and r.data.get("shell") is True and out == ["a", "b"],
              repr(r.output or r.error)[:80])
        await tools["process_stop"].run({"name": "pipe"}, ctx)

        # A workflow that narrows run_command's allowlist narrows this too.
        narrow = build_registry(ws, shell_allowlist={"git"}).subset(["process_start"])[0]
        r = await narrow.run({"name": "narrow", "command": f'"{sys.executable}" -V'}, ctx)
        check("narrowed allowlist applies",
              (not r.ok) and "not an allowed command" in (r.error or ""),
              (r.error or "")[:40])

        (ws / "sub").mkdir()
        r = await tools["process_start"].run(
            {"name": "sub", "command": f'"{sys.executable}" -u -c '
                                       f'"import os; print(os.getcwd())"',
             "cwd": "sub"}, ctx)
        check("cwd inside allowed", r.ok and r.output.strip().endswith("sub"),
              repr(r.output or r.error)[:80])
        await tools["process_stop"].run({"name": "sub"}, ctx)

        # Reaping is the case the runner relies on: a run that ends must not
        # leave a server behind. The server is a grandchild under a shell, so
        # the port going dead proves the whole tree was killed, not the shell.
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        r = await tools["process_start"].run(
            {"name": "srv",
             "command": f'"{sys.executable}" -m http.server {port} '
                        f'--bind 127.0.0.1',
             "shell": True}, ctx)
        check("server started", r.ok, r.error or "")
        check("server listening", await listening(port, want=True))

        reaped = await procs.reap("some-other-run")
        check("other run left alone", reaped == [] and await listening(port, True),
              repr(reaped))

        reaped = await procs.reap("t")
        check("own run reaped", reaped == ["srv"], repr(reaped))
        check("server tree is gone", await listening(port, want=False))

        # A delegated child files its processes under "<run>/child/<id>", and
        # they belong to the run that spawned it. A run whose id merely starts
        # the same way is a different run and keeps its own.
        sleeper = f'"{sys.executable}" -c "import time; time.sleep(30)"'
        for name, owner in (("kid", "t/child/abc"), ("cousin", "t2")):
            await tools["process_start"].run(
                {"name": name, "command": sleeper},
                ToolContext(workspace=ws, run_id=owner))
        reaped = await procs.reap("t")
        check("child's process reaped", reaped == ["kid"]
              and "cousin" in procs._running_procs, repr(reaped))
        await procs.reap("t2")

        # Server shutdown reaps with no run id: every owner, chats included.
        for name, owner in (("run-proc", "run-1"), ("chat-proc", "chat-2")):
            r = await tools["process_start"].run(
                {"name": name, "command": f'"{sys.executable}" -c '
                                          f'"import time; time.sleep(30)"'},
                ToolContext(workspace=ws, run_id=owner))
            check(f"{name} started", r.ok, r.error or "")
        # Deleting a chat stops what the chat started, through the real
        # endpoint. ASGITransport runs the app on this loop, which the process
        # handles are bound to, and skips startup, so no sweep is launched.
        chatmod.CHATS = ws / "chats"
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://forge") as client:
            resp = await client.delete("/api/chats/chat-2")
        check("chat delete ok", resp.status_code == 200, resp.text[:80])
        check("chat's process reaped", "chat-proc" not in procs._running_procs)
        check("others left running", "run-proc" in procs._running_procs)

        r = await tools["process_start"].run(
            {"name": "chat-proc", "command": f'"{sys.executable}" -c '
                                             f'"import time; time.sleep(30)"'},
            ToolContext(workspace=ws, run_id="chat-1"))
        reaped = await procs.reap()
        check("shutdown reaps all owners",
              sorted(reaped) == ["chat-proc", "run-proc"], repr(reaped))
        check("nothing left running", not procs._running_procs,
              repr(list(procs._running_procs)))

        # The same, through the app's real startup and shutdown. Nothing is
        # awaited between them, so the sweeper is cancelled before its first
        # step and never reaches Ollama or the network.
        r = await tools["process_start"].run(
            {"name": "late", "command": f'"{sys.executable}" -c '
                                        f'"import time; time.sleep(30)"'},
            ToolContext(workspace=ws, run_id="chat-3"))
        app = create_app()
        async with app.router.lifespan_context(app):
            sweeper = getattr(app.state, "sweeper", None)
        check("startup starts the sweeper", sweeper is not None)
        check("shutdown cancels the sweeper",
              sweeper is not None and sweeper.cancelled())
        check("app shutdown reaps", not procs._running_procs,
              repr(list(procs._running_procs)))


async def listening(port: int, want: bool) -> bool:
    """Poll for up to three seconds until the port is or is not accepting."""
    for _ in range(30):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                up = True
        except OSError:
            up = False
        if up == want:
            return True
        await asyncio.sleep(0.1)
    return False


asyncio.run(main())
print("\nOK" if not fails else f"\n{fails} FAILURES")
sys.exit(1 if fails else 0)