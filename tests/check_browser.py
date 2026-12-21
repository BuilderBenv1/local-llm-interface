"""Browser smoke test. Needs chromium; no model, no network."""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.tools.base import ToolContext
from forge.tools.registry import build_registry

URL = "data:text/html,<title>Test</title><h1>Hello</h1>"


async def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        ws = Path(d)
        tools = {t.spec.name: t for t in build_registry(ws).subset(
            ["browser_open", "browser_shot", "browser_close"])}
        ctx = ToolContext(workspace=ws, run_id="t")

        r = await tools["browser_open"].run({"url": URL}, ctx)
        if not r.ok:
            print(f"open failed: {r.error}")
            return 1
        assert "Test" in r.output, r.output

        r = await tools["browser_shot"].run({"path": "shot.png"}, ctx)
        assert r.ok, r.error
        assert (ws / "shot.png").exists(), "no screenshot written"

        r = await tools["browser_close"].run({}, ctx)
        assert r.ok, r.error
        r = await tools["browser_close"].run({}, ctx)
        assert r.ok or bool(r.error), r.error

    print("ok")
    return 0


sys.exit(asyncio.run(main()))