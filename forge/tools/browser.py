"""Browser automation using Playwright.

A single shared page per process, lazily started. BrowserOpen navigates to a URL
and returns the title and visible text. BrowserShot saves a PNG. BrowserClick and
BrowserFill operate on selectors. BrowserClose shuts down the browser context.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from playwright.async_api import async_playwright, Browser, BrowserContext, Page

from forge.tools.base import ToolContext, ToolResult, ToolSpec


class _BrowserManager:
    """Manages a single browser context per process, lazily started."""

    def __init__(self):
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._lock = asyncio.Lock()
        self._pw = None
        self._pages = {}

    async def _ensure_browser(self) -> tuple[Browser, BrowserContext]:
        """Lazily start the browser and create a context."""
        # Launching awaits, so without the lock two runs making their first
        # browser call at once would each see no browser, each launch one, and
        # the second would overwrite the first, which is then never closed.
        async with self._lock:
            if self._browser is None or self._context is None:
                # The driver must outlive the launch. `async with
                # async_playwright()` stops it on block exit, which closes the
                # browser it just started, so every later call fails with
                # "target closed".
                if self._pw is None:
                    self._pw = await async_playwright().start()
                self._browser = await self._pw.chromium.launch(headless=True)
                self._context = await self._browser.new_context()
            return self._browser, self._context

    async def _close_browser(self) -> None:
        """Close the browser context and browser."""
        if self._context is not None:
            await self._context.close()
            self._context = None
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None
        self._pages = {}

    def _page(self, key: str = "") -> Page:
        """The page belonging to this run, or the only one open."""
        page = self._pages.get(key)
        if page is not None:
            return page
        if len(self._pages) == 1:
            return next(iter(self._pages.values()))
        if self._pages:
            # With several pages open, picking one means this run would click
            # and type into a page another run is driving.
            raise RuntimeError(
                f"Run '{key}' has no browser page of its own, and "
                f"{len(self._pages)} pages belong to other runs. "
                f"Call browser_open first.")
        raise RuntimeError("Browser not started. Call BrowserOpen first.")

    async def open(self, url: str, key: str = "") -> Page:
        """Navigate to a URL and return the page, tracked under key."""
        browser, context = await self._ensure_browser()
        page = await context.new_page()
        await page.goto(url)
        # A run holds one page. The page it replaces is closed rather than
        # dropped, or every open in a long run would leave a tab behind.
        old = self._pages.get(key)
        self._pages[key] = page
        if old is not None:
            await self._close_quietly(old)
        return page

    async def close_page(self, key: str) -> None:
        """Close the page a run was using, leaving the browser up for other
        runs. Called from the runner's teardown; a run that never opened a
        page is a no-op."""
        page = self._pages.pop(key, None)
        if page is not None:
            await self._close_quietly(page)

    @staticmethod
    async def _close_quietly(page: Page) -> None:
        # The page may already be gone with its browser, and a failed close
        # must not fail the run that is tearing down.
        try:
            await page.close()
        except Exception:                                   # noqa: BLE001
            pass

    async def click(self, selector: str, key: str = "") -> None:
        """Click an element by CSS selector."""
        if self._context is None:
            raise RuntimeError("Browser not started. Call BrowserOpen first.")
        await self._page(key).click(selector)

    async def fill(self, selector: str, text: str, key: str = "") -> None:
        """Fill an input field by CSS selector."""
        if self._context is None:
            raise RuntimeError("Browser not started. Call BrowserOpen first.")
        await self._page(key).fill(selector, text)

    async def screenshot(self, path: str, key: str = "") -> str:
        """Take a screenshot and save to the given path."""
        if self._context is None:
            raise RuntimeError("Browser not started. Call BrowserOpen first.")
        await self._page(key).screenshot(path=path, type="png")
        return str(Path(path).resolve())

    async def close(self) -> None:
        """Close the browser context. Safe to call twice, and at shutdown."""
        self._pages.clear()
        try:
            await self._close_browser()
        except Exception:                                   # noqa: BLE001
            pass


class BrowserOpen:
    spec = ToolSpec(
        name="browser_open",
        description=("Navigate to a URL and return the page title and visible text. "
                     "Use this to load web pages for inspection."),
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL including https://"},
            },
            "required": ["url"],
        },
    )

    def __init__(self, manager: _BrowserManager):
        self._manager = manager

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        url = str(args.get("url", "")).strip()
        if not url:
            return ToolResult(False, error="No URL was given.")

        try:
            page = await self._manager.open(url, ctx.run_id)
            title = await page.title() or ""
            content = await page.content()
            # Extract visible text from the HTML
            import re
            visible_text = re.findall(r'<[^>]*>([^<]+)</[^>]*>', content)
            text_lines = [t.strip() for t in visible_text if t.strip()]
            text = "\n".join(text_lines[:100])  # Limit to first 100 lines
            return ToolResult(
                True,
                output=f"Title: {title}\n\nVisible text:\n{text}",
                data={"url": url, "title": title},
            )
        except Exception as e:
            return ToolResult(False, error=f"Failed to open URL: {e}")


class BrowserShot:
    spec = ToolSpec(
        name="browser_shot",
        description=("Save a screenshot of the current page as a PNG file. "
                     "The path is relative to the workspace."),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path for the PNG file."},
            },
            "required": ["path"],
        },
    )

    def __init__(self, manager: _BrowserManager):
        self._manager = manager

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        path_str = str(args.get("path", "")).strip()
        if not path_str:
            return ToolResult(False, error="No path was given.")
        # page.screenshot resolves against the process cwd, so pin it to the
        # workspace or the file lands where the agent cannot see it.
        target = (ctx.workspace / path_str).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        path_str = str(target)

        try:
            result_path = await self._manager.screenshot(path=path_str, key=ctx.run_id)
            return ToolResult(
                True,
                output=f"Screenshot saved to {result_path}",
                data={"path": result_path},
            )
        except Exception as e:
            return ToolResult(False, error=f"Failed to take screenshot: {e}")


class BrowserClick:
    spec = ToolSpec(
        name="browser_click",
        description=("Click an element on the page by CSS selector. "
                     "Use this to interact with buttons, links, or other clickable elements."),
        parameters={
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector for the element."},
            },
            "required": ["selector"],
        },
    )

    def __init__(self, manager: _BrowserManager):
        self._manager = manager

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        selector = str(args.get("selector", "")).strip()
        if not selector:
            return ToolResult(False, error="No selector was given.")

        try:
            await self._manager.click(selector, ctx.run_id)
            return ToolResult(True, output=f"Clicked element with selector '{selector}'")
        except Exception as e:
            return ToolResult(False, error=f"Failed to click element: {e}")


class BrowserFill:
    spec = ToolSpec(
        name="browser_fill",
        description=("Fill an input field on the page by CSS selector. "
                     "Use this to enter text into form fields."),
        parameters={
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector for the input."},
                "text": {"type": "string", "description": "Text to fill into the field."},
            },
            "required": ["selector", "text"],
        },
    )

    def __init__(self, manager: _BrowserManager):
        self._manager = manager

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        selector = str(args.get("selector", "")).strip()
        text = str(args.get("text", "")).strip()
        if not selector:
            return ToolResult(False, error="No selector was given.")
        if not text:
            return ToolResult(False, error="No text was given.")

        try:
            await self._manager.fill(selector, text, ctx.run_id)
            return ToolResult(True, output=f"Filled '{selector}' with '{text}'")
        except Exception as e:
            return ToolResult(False, error=f"Failed to fill field: {e}")


class BrowserClose:
    spec = ToolSpec(
        name="browser_close",
        description=("Close the browser and free resources. Call this when done "
                     "using the browser to avoid leaving processes running."),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    )

    def __init__(self, manager: _BrowserManager):
        self._manager = manager

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            await self._manager.close()
            return ToolResult(True, output="Browser closed.")
        except Exception as e:
            return ToolResult(False, error=f"Failed to close browser: {e}")


MANAGER = _BrowserManager()


def build_browser_tools() -> list[Any]:
    """Build the browser tools with a shared manager."""
    manager = MANAGER
    return [
        BrowserOpen(manager),
        BrowserShot(manager),
        BrowserClick(manager),
        BrowserFill(manager),
        BrowserClose(manager),
    ]
