"""Native tools must be offered only to models that advertise them.

Drives run_agent and chat.send rather than the fake's own chat, so each gate
itself is what is under test. Run directly: python tests/check_native_tools.py
"""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge import chat as chatmod
from forge.harness.agent import run_agent
from forge.llm import Completion, ModelInfo
from forge.tools.base import ToolContext
from forge.tools.registry import build_registry

FENCED = "```tool\nname: read_file\npath: a.py\n```"


class Fake:
    def __init__(self, caps, replies):
        self.caps = set(caps)
        self.replies = list(replies)
        self.bodies = []

    async def info(self, model):
        return ModelInfo(name=model, capabilities=set(self.caps))

    async def chat(self, model, messages, *, num_ctx=0, num_predict=0,
                   temperature=0.0, on_text=None, tools=None, think=False):
        self.bodies.append(tools)
        if self.replies:
            return self.replies.pop(0)
        return Completion(text="done")


async def drive(caps, replies):
    tmp = tempfile.mkdtemp()
    root = Path(tmp)
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    tools = build_registry(root).subset(["read_file"])
    engine = Fake(caps, replies)
    result = await run_agent(engine, "fake:latest", "You test things.",
                             "Read a.py.", tools,
                             ToolContext(workspace=root, run_id="check"),
                             max_tool_calls=4)
    return engine, result


async def drive_chat(caps, replies):
    root = Path(tempfile.mkdtemp())
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    # send() saves the chat; keep that out of the real ~/.forge.
    chatmod.CHATS = root / "chats"
    tools = build_registry(root).subset(["read_file"])
    engine = Fake(caps, replies)
    chat = chatmod.Chat(id="check", workspace=str(root))
    message = await chatmod.send(chat, "Read a.py.", engine, tools,
                                 ToolContext(workspace=root, run_id="check"),
                                 model="fake:latest", max_tool_calls=4)
    return engine, message


async def main() -> int:
    # Advertised: native schemas go in the body and tool_calls are honoured.
    engine, result = await drive(
        {"tools"},
        [Completion(tool_calls=[{"name": "read_file",
                                 "args": {"path": "a.py"}}]),
         Completion(text="done")])
    assert engine.bodies[0] is not None, "no native tools were sent"
    assert engine.bodies[0][0]["function"]["name"] == "read_file"
    assert [s for s in result.steps if s["tool"] == "read_file" and s["ok"]], \
        result.steps

    # Not advertised: no tools in the body, fenced blocks still parse.
    engine, result = await drive(set(), [Completion(text=FENCED),
                                         Completion(text="done")])
    assert engine.bodies[0] is None, "native tools sent to a fenced-only model"
    assert [s for s in result.steps if s["tool"] == "read_file" and s["ok"]], \
        result.steps

    # The same two cases through chat, which has its own copy of the gate.
    engine, message = await drive_chat(
        {"tools"},
        [Completion(tool_calls=[{"name": "read_file",
                                 "args": {"path": "a.py"}}]),
         Completion(text="done")])
    assert engine.bodies[0] is not None, "chat sent no native tools"
    assert engine.bodies[0][0]["function"]["name"] == "read_file"
    assert [t for t in message.tools if t["tool"] == "read_file" and t["ok"]], \
        message.tools

    engine, message = await drive_chat(set(), [Completion(text=FENCED),
                                               Completion(text="done")])
    assert engine.bodies[0] is None, "chat sent native tools to a fenced-only model"
    assert [t for t in message.tools if t["tool"] == "read_file" and t["ok"]], \
        message.tools

    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))