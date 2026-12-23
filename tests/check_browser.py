"""Browser smoke test. Needs chromium; no model, no network."""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.tools.base import ToolContext
from forge.tools.browser import _BrowserManager, async_playwright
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

    await check_pages_per_run()
    await check_single_launch()
    print("ok")
    return 0


async def check_pages_per_run() -> None:
    """A finished run's page is closed; the browser and other runs' pages
    stay up, and re-opening within a run does not leak the old page."""
    m = _BrowserManager()
    try:
        first = await m.open(URL, "a")
        second = await m.open(URL, "a")
        assert first.is_closed(), "replaced page was left open"
        other = await m.open(URL, "b")

        # With two runs' pages open, a third run must not be handed either.
        assert m._page("a") is second and m._page("b") is other
        try:
            m._page("c")
        except RuntimeError as e:
            assert "'c'" in str(e) and "browser_open" in str(e), str(e)
        else:
            raise AssertionError("run c was given another run's page")

        await m.close_page("a")
        assert second.is_closed(), "run a's page was not closed"
        assert "a" not in m._pages, "run a is still tracked"

        # Even with a single page open, it is run b's, not run a's.
        try:
            m._page("a")
        except RuntimeError as e:
            assert "'a'" in str(e) and "browser_open" in str(e), str(e)
        else:
            raise AssertionError("run a was given run b's only page")
        assert not other.is_closed(), "closing run a closed run b's page"
        assert m._browser is not None and m._browser.is_connected(), \
            "closing a page took the browser down"

        # A delegated child's page belongs to the run that spawned it.
        kid = await m.open(URL, "b/child/x")
        await m.close_page("b")
        assert other.is_closed() and kid.is_closed(), \
            "run b's child page was left open"

        await m.close_page("never-opened")
    finally:
        await m.close()


async def check_single_launch() -> None:
    """Two first calls at once must launch one browser, not two. Launches are
    counted because comparing the returned browsers proves nothing: without
    the lock both callers return the second launch and the first is orphaned.
    """
    m = _BrowserManager()
    m._pw = await async_playwright().start()
    chromium = m._pw.chromium
    real_launch, launches = chromium.launch, []

    async def counting_launch(*a, **kw):
        browser = await real_launch(*a, **kw)
        launches.append(browser)
        return browser

    chromium.launch = counting_launch
    try:
        await asyncio.gather(m._ensure_browser(), m._ensure_browser())
        assert len(launches) == 1, f"{len(launches)} browsers launched"
    finally:
        for browser in launches[:-1]:
            await browser.close()
        await m.close()


sys.exit(asyncio.run(main()))