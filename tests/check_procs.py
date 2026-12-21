"""Process checks. No model, no network, no GPU - runs in under a second."""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


asyncio.run(main())
print("\nOK" if not fails else f"\n{fails} FAILURES")
sys.exit(1 if fails else 0)