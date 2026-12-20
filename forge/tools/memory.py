"""Pinning a fact so compaction cannot eat it.

The summary is allowed to be lossy. Pins are not. A model that decides
something mid-run has to be able to say so in a form that survives forty more
turns, without asking the user to repeat themselves.
"""
from __future__ import annotations

from typing import Any

from forge.tools.base import ToolContext, ToolResult, ToolSpec

PIN_CAP = 400
PINS_CAP = 12


class Remember:
    spec = ToolSpec(
        name="remember",
        description=("Pin a fact that must survive the rest of this "
                     "conversation - a decision, a path, a constraint, a "
                     "preference. Use it when you learn something you would "
                     "otherwise have to derive again. Do not pin what you can "
                     "just read off the disk."),
        parameters={
            "type": "object",
            "properties": {
                "fact": {"type": "string",
                         "description": "One short sentence that stands alone."},
            },
            "required": ["fact"],
        },
    )

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        fact = " ".join(str(args.get("fact", "")).split())[:PIN_CAP]
        if not fact:
            return ToolResult(False, error="No fact was given.")
        pins: list[str] = ctx.settings.setdefault("pins", [])
        if fact in pins:
            return ToolResult(True, output="Already pinned.")
        pins.append(fact)
        del pins[:-PINS_CAP]
        await ctx.event("pin", {"fact": fact})
        return ToolResult(True, output=f"Pinned: {fact}")