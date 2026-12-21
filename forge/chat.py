"""Ask mode: a conversation with tools.

The same engine and bounded tool loop the workflow harness uses, driven
conversationally instead of from a graph.

The thing that makes this hard is not the chat - it is that a conversation is a
transcript that grows every single turn. Left alone it fills the context window,
and Ollama then silently discards the oldest half of the prompt with no error.
That is the exact failure this project exists to prevent, so compaction is not
an optional nicety here; it is the feature.

Compaction is lossy, so two things are deliberately kept outside it: the folder
the chat is pointed at, and the pinned facts. The opening ask is pinned
automatically, because the one thing a summary must never eat is the goal.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from forge.harness.agent import (NO_TOOLS_LEFT, STUCK, clean_reply,
                                 extract_tool_call, strip_tool_calls,
                                 _build_system)
from forge import claude_code
from forge import kimi as kimimod
from forge.llm import Engine, estimate_tokens
from forge.tools.base import Tool, ToolContext, ToolResult

CHATS = Path.home() / ".forge" / "chats"
ASK = Path.home() / ".forge" / "ask"

# Project notes the agent is given every turn, if the folder keeps any.
BRIEF_NAMES = ("FORGE.md", ".forge/context.md")
BRIEF_CAP = 6000          # hard: this rides on every single turn
PINS_CAP = 12             # facts compaction is forbidden to eat
PIN_CHARS = 400

SYSTEM = """You are a direct, capable assistant running on this computer.

- Answer the question that was asked. Do not restate it back.
- No preamble. Never open with "Great", "Certainly", "Sure", or "I'd be happy to".
- When you use a tool, use it. Do not narrate what you are about to do.
- Say plainly when you do not know something or cannot find it.
- Be concise by default. Give detail when the question needs detail."""

SUMMARY_PROMPT = """Summarise the conversation so far so it can be continued
without the full transcript.

Keep: what the user is trying to achieve, decisions made, file paths, names,
numbers, and anything still outstanding. Drop pleasantries and repetition.
Never invent anything that was not said. Write it as notes, not prose."""


@dataclass
class Message:
    role: str                      # user | assistant | tool | note
    content: str
    at: float = field(default_factory=time.time)
    tools: list[dict] = field(default_factory=list)
    engine: str = "local"          # local | claude - never inferred, recorded
    model: str = ""
    cost: float = 0.0


@dataclass
class Chat:
    id: str
    title: str = "New chat"
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    model: str = ""
    think: bool = False
    workspace: str = ""            # absolute; "" means this chat's scratch dir
    pinned: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    summary: str = ""              # compacted older turns
    compactions: int = 0
    claude_session: str = ""       # so a Claude turn continues the last one
    kimi_session: str = ""         # and likewise for Kimi

    def to_dict(self) -> dict:
        d = asdict(self)
        d["messages"] = [asdict(m) if not isinstance(m, dict) else m
                         for m in self.messages]
        return d


def _path(chat_id: str) -> Path:
    safe = "".join(c for c in chat_id if c.isalnum() or c in "-_")
    return CHATS / f"{safe}.json"


def new_chat(model: str = "", think: bool = False) -> Chat:
    CHATS.mkdir(parents=True, exist_ok=True)
    return Chat(id=uuid.uuid4().hex[:12], model=model, think=think)


def save(chat: Chat) -> None:
    CHATS.mkdir(parents=True, exist_ok=True)
    chat.updated = time.time()
    p = _path(chat.id)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(chat.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(p)


def load(chat_id: str) -> Chat | None:
    p = _path(chat_id)
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    msgs = [Message(**m) for m in raw.pop("messages", [])]
    return Chat(**raw, messages=msgs)


def list_chats() -> list[dict]:
    if not CHATS.exists():
        return []
    out = []
    for p in CHATS.glob("*.json"):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            out.append({"id": raw["id"], "title": raw.get("title", "Chat"),
                        "updated": raw.get("updated", 0),
                        "workspace": raw.get("workspace", ""),
                        "messages": len(raw.get("messages", []))})
        except Exception:
            continue
    return sorted(out, key=lambda c: -c["updated"])


def delete(chat_id: str) -> None:
    _path(chat_id).unlink(missing_ok=True)


# ------------------------------------------------------------- workspace --
def workspace_for(chat: Chat) -> Path:
    """Where this chat's tools are jailed to.

    A chat pointed at a real folder works there; an unpointed one gets its own
    scratch dir, as before. Resolved every turn, so a folder that disappears
    falls back instead of failing the turn.
    """
    if chat.workspace:
        p = Path(chat.workspace)
        if p.is_dir():
            return p.resolve()
    p = ASK / chat.id
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_workspace(chat: Chat, raw: str) -> Path:
    """Point a chat at a folder. Validated once, here, so the tool jail is
    never built on a path that turns out not to exist."""
    if not str(raw).strip():
        chat.workspace = ""
        return workspace_for(chat)
    p = Path(raw).expanduser()
    if not p.exists():
        raise ValueError(f"{p} does not exist.")
    if not p.is_dir():
        raise ValueError(f"{p} is a file, not a folder.")
    chat.workspace = str(p.resolve())
    return p.resolve()


def brief(workspace: Path) -> str:
    """The project's own notes, capped hard.

    A brief that grows to fill the window has replaced the problem it was meant
    to solve, so this is truncated rather than trusted.
    """
    for name in BRIEF_NAMES:
        f = workspace / name
        try:
            if f.is_file():
                text = f.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    return text[:BRIEF_CAP]
        except OSError:
            continue
    return ""


def pin(chat: Chat, fact: str) -> bool:
    fact = " ".join(fact.split())[:PIN_CHARS]
    if not fact or fact in chat.pinned:
        return False
    chat.pinned.append(fact)
    del chat.pinned[:-PINS_CAP]
    return True


# ----------------------------------------------------------------- turn ----
def _build_messages(chat: Chat, tools: list[Tool],
                    workspace: Path | None = None) -> list[dict]:
    system = _build_system(SYSTEM, tools) if tools else SYSTEM
    if workspace:
        system += (f"\n\n## Where you are\n\nYou are working in {workspace}. "
                   f"Paths you give a tool are relative to it, and nothing "
                   f"outside it can be reached.")
        note = brief(workspace)
        if note:
            system += f"\n\n## Project notes\n\n{note}"
    if chat.pinned:
        # Outside the summary on purpose: a summary is lossy and the goal is not.
        system += ("\n\n## Pinned - these must survive\n\n"
                   + "\n".join(f"- {p}" for p in chat.pinned))
    if chat.summary:
        system += f"\n\n## Earlier in this conversation\n\n{chat.summary}"
    out = [{"role": "system", "content": system}]
    for m in chat.messages:
        if m.role in ("user", "assistant"):
            out.append({"role": m.role, "content": m.content})
    return out


def _prompt_size(messages: list[dict]) -> int:
    return sum(estimate_tokens(m.get("content", "")) for m in messages) + 8 * len(messages)


async def compact(chat: Chat, engine: Engine, model: str, context_window: int,
                  keep_recent: int = 4) -> bool:
    """Fold older turns into a summary.

    Keeps the most recent exchanges verbatim, because those carry the thread of
    what is happening now, and replaces everything before them with notes. The
    pins are handed to the summariser so names, paths and decisions survive
    consistent, and they are re-injected separately every turn regardless of
    what the summary ends up saying.
    """
    if len(chat.messages) <= keep_recent + 2:
        return False

    older = chat.messages[:-keep_recent]
    transcript = "\n\n".join(
        f"{m.role.upper()}: {m.content[:2000]}" for m in older
        if m.role in ("user", "assistant"))
    if not transcript.strip():
        return False

    prior = f"Notes so far:\n{chat.summary}\n\n" if chat.summary else ""
    pinned = ("Facts that must not be lost:\n"
              + "\n".join(f"- {p}" for p in chat.pinned) + "\n\n") if chat.pinned else ""
    result = await engine.chat(
        model,
        [{"role": "system", "content": SUMMARY_PROMPT},
         {"role": "user", "content": f"{pinned}{prior}Conversation:\n\n{transcript}"}],
        num_ctx=context_window, num_predict=700, temperature=0.2, think=False)

    chat.summary = result.text.strip() or chat.summary
    chat.messages = chat.messages[-keep_recent:]
    chat.compactions += 1
    return True


async def send(
    chat: Chat,
    text: str,
    engine: Engine,
    tools: list[Tool],
    ctx: ToolContext,
    *,
    model: str,
    context_window: int = 16384,
    max_output_tokens: int = 2000,
    max_tool_calls: int = 6,
    on_text: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict], Awaitable[None]] | None = None,
) -> Message:
    """One user turn: compact if needed, then run the bounded tool loop."""
    chat.messages.append(Message("user", text))
    if chat.title == "New chat":
        chat.title = (text.strip().splitlines()[0] or "Chat")[:60]

    # Resolved once, before anything runs: the jail is set for the whole turn,
    # and the pins travel with the turn rather than in the model's memory.
    workspace = workspace_for(chat)
    ctx.workspace = workspace
    ctx.settings.setdefault("pins", list(chat.pinned))
    if not chat.pinned:
        pin(chat, text)          # the opening ask must outlive every compaction

    if claude_code.is_claude(model):
        return await _send_claude(chat, text, model=model, tools=tools,
                                  on_text=on_text, on_event=on_event)

    if kimimod.is_kimi(model):
        return await _send_kimi(chat, text, model=model,
                                on_text=on_text, on_event=on_event)

    # Compact BEFORE sending, never after. Discovering the prompt was too big
    # by having it silently truncated is the failure we are avoiding.
    budget = context_window - max_output_tokens - 400
    while _prompt_size(_build_messages(chat, tools, workspace)) > budget:
        # Announce only a compaction that actually happened. The loop exits by
        # asking compact() to run and being told there is nothing left to fold,
        # so announcing before the attempt reports one compaction too many.
        if not await compact(chat, engine, model, context_window):
            break
        if on_event:
            await on_event("compacting", {"turns": len(chat.messages)})

    by_name = {t.spec.name: t for t in tools}
    messages = _build_messages(chat, tools, workspace)
    used_tools: list[dict] = []
    fail_streak: dict[str, int] = {}
    reply = ""

    for turn in range(max_tool_calls + 1):
        forced = turn == max_tool_calls
        if forced and tools:
            messages.append({"role": "user", "content": NO_TOOLS_LEFT})

        # Fakes and third-party engines may not implement info().
        info = await engine.info(model) if hasattr(engine, "info") else None
        caps = getattr(info, "capabilities", None) or ()
        # Only the plain engine takes native tools. chat_call is the same as
        # engine.chat here (no MOA), so we can pass native schemas directly.
        plain = True
        native = ([t.spec.to_native_schema() for t in tools]
                  if plain and tools and "tools" in caps else None)
        completion = await engine.chat(
            model, messages, num_ctx=context_window,
            num_predict=max_output_tokens, temperature=0.4,
            think=(chat.think and not forced), on_text=on_text,
            **({"tools": native} if native else {}))

        reply = clean_reply(completion.text)
        call = None
        if not forced:
            calls = getattr(completion, "tool_calls", None) or []
            if calls:
                first = calls[0]
                call = (first.get("name", ""), first.get("args") or {})
            else:
                call = extract_tool_call(reply)
        if call is None:
            reply = strip_tool_calls(reply) or reply
            break

        # This turn was a tool call, not an answer. Its tokens have already
        # been streamed, so tell the client to discard them - otherwise the
        # user watches raw tool-call syntax type itself out before the reply.
        if on_event:
            await on_event("text.reset", {})

        name, args = call
        tool = by_name.get(name)
        messages.append({"role": "assistant", "content": reply})
        if tool is None:
            messages.append({"role": "user", "content":
                             f"There is no tool called '{name}'. Available: "
                             f"{', '.join(by_name) or 'none'}."})
            continue

        if on_event:
            await on_event("tool.start", {"tool": name, "args": args})
        try:
            outcome: ToolResult = await tool.run(args, ctx)
        except Exception as e:                                  # noqa: BLE001
            outcome = ToolResult(False, error=f"The tool failed: {e}")
        used_tools.append({"tool": name, "ok": outcome.ok, "error": outcome.error})
        if on_event:
            await on_event("tool.done", {"tool": name, "ok": outcome.ok,
                                         "error": outcome.error})

        fail_streak[name] = 0 if outcome.ok else fail_streak.get(name, 0) + 1
        parts = [f"Result of {name}:", "", outcome.for_model()]
        if fail_streak.get(name, 0) >= 3:
            parts += ["", STUCK.format(tool=name, n=fail_streak[name])]
            fail_streak[name] = 0
        messages.append({"role": "user", "content": "\n".join(parts)})

    # Tools append to ctx.settings["pins"]; fold them back onto the chat.
    chat.pinned = list(ctx.settings.get("pins", chat.pinned))[:PINS_CAP]

    message = Message("assistant", reply, tools=used_tools)
    chat.messages.append(message)
    save(chat)
    return message


async def _send_claude(
    chat: Chat,
    text: str,
    *,
    model: str,
    tools: list[Tool],
    on_text: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict], Awaitable[None]] | None = None,
) -> Message:
    """A turn answered by Claude Code instead of a local model.

    No compaction happens here. Claude Code keeps its own session, so the
    transcript this project has to manage is only the local one - the two
    engines do not share a context and are not pretending to.
    """
    if on_event:
        await on_event("engine", {"engine": "claude",
                                  "model": claude_code.alias(model)})

    result = await claude_code.send(
        text, model=model, session_id=chat.claude_session,
        allow_tools=bool(tools), on_text=on_text)

    if result.session_id:
        chat.claude_session = result.session_id

    served = result.model or claude_code.alias(model)
    message = Message("assistant", result.text or result.error,
                      tools=result.tools, engine="claude",
                      model=served, cost=result.cost_usd)
    chat.messages.append(message)
    save(chat)

    if on_event and result.error:
        await on_event("error", {"message": result.error})
    return message


async def _send_kimi(
    chat: Chat,
    text: str,
    *,
    model: str,
    on_text: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict], Awaitable[None]] | None = None,
) -> Message:
    """A turn answered by Kimi.

    Kimi keeps its own session, like Claude does, so nothing is compacted here
    either. Its CLI returns the finished message rather than streaming it, so
    the turn is announced before it starts - otherwise the interface would sit
    blank with nothing to say for itself.
    """
    if on_event:
        await on_event("engine", {"engine": "kimi",
                                  "model": kimimod.alias(model),
                                  "streams": False})

    result = await kimimod.send(text, model=model,
                                session_id=chat.kimi_session, on_text=on_text)

    if result.session_id:
        chat.kimi_session = result.session_id

    message = Message("assistant", result.text or result.error,
                      tools=result.tools, engine="kimi",
                      model=kimimod.alias(model).split("/")[-1])
    chat.messages.append(message)
    save(chat)

    if on_event and result.error:
        await on_event("error", {"message": result.error})
    return message


class ChatHost:
    """The slice of Runner that delegation actually needs.

    Chat has no graph, so there is no Runner to hand the orchestrator tools.
    This carries only the attributes delegation reads, and nothing else - a
    child still runs as a bounded run_agent loop with its own context.
    """

    def __init__(self, engine: Engine, registry, model: str,
                 context_window: int):
        from forge.library import load_agents
        self.engine = engine
        self.tools = registry
        self.default_model = model
        self.context_window = context_window
        self.router = None
        self.children: dict = {}
        self.agents = load_agents()[0]