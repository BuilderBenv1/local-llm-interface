"""Tool-result spillover: an oversized result is stored, never thrown away.

Both tool loops (harness/agent.py and chat.py) put results into context
through render() below - one implementation, two call sites. A result over
the configured threshold is written whole to the state database and replaced
in context by a stub carrying its id, size, and head/tail excerpts, plus a
worked example of the fetch_stored_result call that pages through the rest.

fetch_stored_result is callable in both loops without being advertised in
the system prompt: until a stored result exists it would only dilute tool
selection - accuracy on small models falls off past roughly five choices -
and the stub teaches its use at exactly the moment it becomes useful.

The threshold is characters, not tokens, because that is what the loops
measure; the state_config row explains that it should be tuned to the model's
context window. Results at or under it now enter context WHOLE - the old
fixed 6k head/tail truncation no longer applies on these paths, because a
truncation the model cannot recover from is precisely what this exists to
end.
"""
from __future__ import annotations

from typing import Any

from forge import state
from forge.tools.base import ToolContext, ToolResult, ToolSpec

_UNCAPPED = 10 ** 9
# Below this, the config is not even consulted - a spill threshold under 2000
# chars would make stubs bigger than the results they replace.
FLOOR = 2000
HEAD, TAIL = 2000, 800
DEFAULT_LIMIT = 4000
MAX_LIMIT = 8000


class SpillStore:
    def __init__(self, path=None):
        self._db = state.connect(path)

    def close(self) -> None:
        self._db.close()

    def threshold(self) -> int:
        r = self._db.execute("SELECT value FROM state_config WHERE name = ?",
                             ("spill_threshold",)).fetchone()
        return max(FLOOR, int(r["value"])) if r else 20000

    def save(self, *, run_id: str, tool: str, content: str) -> str:
        result_id = state.new_id()
        self._db.execute(
            "INSERT INTO stored_results (result_id, run_id, tool, size, "
            "content) VALUES (?, ?, ?, ?, ?)",
            (result_id, run_id, tool, len(content), content))
        self._db.commit()
        return result_id

    def fetch(self, result_id: str) -> dict[str, Any] | None:
        r = self._db.execute(
            "SELECT * FROM stored_results WHERE result_id = ?",
            (result_id,)).fetchone()
        return dict(r) if r else None


def render(outcome: ToolResult, tool: str, ctx: ToolContext) -> str:
    """THE way a tool result becomes context. Small results pass through
    whole; big ones are stored and stubbed."""
    text = outcome.for_model(cap=_UNCAPPED)
    if len(text) <= FLOOR:
        return text
    store = SpillStore()
    try:
        if len(text) <= store.threshold():
            return text
        result_id = store.save(run_id=ctx.run_id, tool=tool, content=text)
    finally:
        store.close()
    return (
        f"[This result is {len(text):,} characters - too large to show "
        f"whole. It was stored in full as result {result_id}.]\n"
        f"[To read the rest, call fetch_stored_result, for example:]\n"
        f"```tool\n"
        f"name: fetch_stored_result\n"
        f"id: {result_id}\n"
        f"offset: {HEAD}\n"
        f"```\n\n"
        f"--- the first {HEAD:,} characters ---\n{text[:HEAD]}\n\n"
        f"--- the last {TAIL:,} characters ---\n{text[-TAIL:]}")


class FetchStoredResult:
    spec = ToolSpec(
        name="fetch_stored_result",
        description=("Read part of a stored tool result that was too large "
                     "to show whole. Page through it with offset and limit."),
        parameters={
            "type": "object",
            "properties": {
                "id": {"type": "string",
                       "description": "The stored result id from the stub."},
                "offset": {"type": "integer",
                           "description": "Character position to start from, "
                                          "0-based. Defaults to 0."},
                "limit": {"type": "integer",
                          "description": f"Characters to return, at most "
                                         f"{MAX_LIMIT}. Defaults to "
                                         f"{DEFAULT_LIMIT}."},
            },
            "required": ["id"],
        },
    )

    def __init__(self, path=None):
        self._path = path

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        result_id = str(args.get("id", "")).strip()
        if not result_id:
            return ToolResult(False, error="Which stored result? Pass the id "
                                           "from the stub.")
        try:
            offset = max(0, int(args.get("offset") or 0))
            limit = min(MAX_LIMIT, max(200,
                                       int(args.get("limit") or DEFAULT_LIMIT)))
        except (TypeError, ValueError):
            return ToolResult(False, error="offset and limit must be plain "
                                           "numbers.")
        store = SpillStore(self._path)
        try:
            row = store.fetch(result_id)
        finally:
            store.close()
        if row is None:
            return ToolResult(False, error=(
                f"No stored result '{result_id}'. Use the id exactly as the "
                f"stub gave it."))
        content = row["content"]
        chunk = content[offset:offset + limit]
        if not chunk:
            return ToolResult(False, error=(
                f"Offset {offset:,} is past the end - the stored result is "
                f"{len(content):,} characters."))
        end = offset + len(chunk)
        trailer = (f"\n[more remains: continue with offset: {end}]"
                   if end < len(content) else "\n[end of stored result]")
        return ToolResult(
            True,
            output=f"[chars {offset:,}-{end:,} of {len(content):,}]\n"
                   f"{chunk}{trailer}",
            data={"id": result_id, "offset": offset, "end": end,
                  "size": len(content)})
