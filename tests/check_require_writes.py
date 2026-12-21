"""require_writes must keep a build step alive until it actually writes.

Run directly: python tests/check_require_writes.py
"""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.harness.agent import extract_tool_call, run_agent
from forge.llm import Completion
from forge.tools.registry import build_registry
from forge.tools.base import ToolContext


def check_parser() -> None:
    # The whole call on the fence line, with no newlines at all.
    got = extract_tool_call("```tool name: edit_file path: a.py old_text: x```")
    assert got == ("edit_file", {"path": "a.py", "old_text": "x"}), got

    # A real newline written as the two characters \n.
    got = extract_tool_call("```tool\\nname: read_file\\npath: a.py\\n```")
    assert got == ("read_file", {"path": "a.py"}), got

    # The documented shape must still parse.
    got = extract_tool_call("```tool\nname: read_file\npath: a.py\n```")
    assert got == ("read_file", {"path": "a.py"}), got

    assert extract_tool_call("no block here") is None


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.turns = 0

    async def chat(self, model, messages, **kw):
        self.turns += 1
        return Completion(text=self.replies.pop(0) if self.replies else "")


async def check_loop() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.py").write_text("a = 1\n", encoding="utf-8")
        (root / "b.py").write_text("b = 1\n", encoding="utf-8")
        tools = build_registry(root).subset(["read_file", "write_file"])

        read_a = "```tool\nname: read_file\npath: a.py\n```"
        read_b = "```tool\nname: read_file\npath: b.py\n```"
        engine = Scripted([
            read_a, read_b, read_a, read_b,
            "```tool\nname: write_file\npath: c.py\ncontent: c = 1\n```",
            "done",
        ])

        result = await run_agent(
            engine, "fake:latest", "You build things.", "Make c.py.",
            tools, ToolContext(workspace=root, run_id="check"),
            max_tool_calls=2, min_tool_calls=1, require_writes=True)

        assert [s for s in result.steps if s["tool"] == "write_file" and s["ok"]], \
            result.steps
        assert (root / "c.py").exists()
        # The landing was held open well past max_tool_calls=2.
        assert engine.turns > 2, engine.turns


def main() -> int:
    check_parser()
    asyncio.run(check_loop())
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())