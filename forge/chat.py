"""Ask mode: a conversation with tools.

The same engine and bounded tool loop the workflow harness uses, driven
conversationally instead of from a graph.

The thing that makes this hard is not the chat - it is that a conversation is a
transcript that grows every single turn. Left alone it fills the context window,
and Ollama then silently discards the oldest half of the prompt with no error.
That is the exact failure this project exists to prevent, so compaction is not
an optional nicety here; it is the feature.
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
from forge import ledger, preroute
from forge import kimi as kimimod
from forge.llm import Engine, estimate_tokens
from forge.routing.context import ContextPlan, plan as plan_context
from forge.tools.base import Tool, ToolContext, ToolResult

CHATS = Path.home() / ".forge" / "chats"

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
    engine: str = "local"          # local | claude | kimi | cache | code | classifier
    model: str = ""
    cost: float = 0.0
    executions: list[str] = field(default_factory=list)   # ledger rows behind it


@dataclass
class Chat:
    id: str
    title: str = "New chat"
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    model: str = ""
    think: bool = False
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
                        "messages": len(raw.get("messages", []))})
        except Exception:
            continue
    return sorted(out, key=lambda c: -c["updated"])


def delete(chat_id: str) -> None:
    _path(chat_id).unlink(missing_ok=True)


# ----------------------------------------------------------------- turn ----
def _build_messages(chat: Chat, tools: list[Tool],
                    plan: ContextPlan | None = None) -> list[dict]:
    """The prompt for this turn, shaped by the context strategy.

    full     every stored turn, plus the notes from any earlier compaction
    summary  the same - the difference is that summary compacts eagerly, so
             by the time this runs only the last few turns are left verbatim
    trimmed  the system prompt and the last few exchanges, nothing older and
             no notes. The transcript itself is untouched; older turns are
             simply not sent.
    """
    trimmed = plan is not None and plan.strategy == "trimmed"
    system = _build_system(SYSTEM, tools) if tools else SYSTEM
    if chat.summary and not trimmed:
        system += f"\n\n## Earlier in this conversation\n\n{chat.summary}"
    turns = [m for m in chat.messages if m.role in ("user", "assistant")]
    if trimmed:
        turns = turns[-(plan.turns * 2 + 1):]       # +1: the question being asked
        while turns and turns[0].role != "user":
            turns = turns[1:]
    out = [{"role": "system", "content": system}]
    out += [{"role": m.role, "content": m.content} for m in turns]
    return out


def _prompt_size(messages: list[dict]) -> int:
    return sum(estimate_tokens(m.get("content", "")) for m in messages) + 8 * len(messages)


async def compact(chat: Chat, engine: Engine, model: str, context_window: int,
                  keep_recent: int = 4) -> bool:
    """Fold older turns into a summary.

    Keeps the most recent exchanges verbatim, because those carry the thread of
    what is happening now, and replaces everything before them with notes. The
    first user message is preserved separately in the summary prompt so the
    original goal can never be summarised away.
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
    result = await engine.chat(
        model,
        [{"role": "system", "content": SUMMARY_PROMPT},
         {"role": "user", "content": f"{prior}Conversation:\n\n{transcript}"}],
        num_ctx=context_window, num_predict=700, temperature=0.2, think=False)

    chat.summary = result.text.strip() or chat.summary
    chat.messages = chat.messages[-keep_recent:]
    chat.compactions += 1
    return True


def last_answer(chat: Chat) -> Message | None:
    for m in reversed(chat.messages):
        if m.role == "assistant":
            return m
        if m.role == "user":
            return None
    return None


async def send(chat: Chat, text: str, engine: Engine, tools: list[Tool],
               ctx: ToolContext, *, model: str, **kw: Any) -> Message:
    """One user turn, recorded in the ledger as one task.

    Sending a new message is the signal that the previous answer was good
    enough to move on from, so that turn is marked accepted here - lazily,
    and only if nothing (a regenerate, a failure) already said otherwise.
    """
    previous = last_answer(chat)
    if previous is not None:
        ledger.mark(previous.executions, "accepted")
    return await _turn(chat, text, engine, tools, ctx, model=model, **kw)


async def regenerate(chat: Chat, engine: Engine, tools: list[Tool],
                     ctx: ToolContext, *, model: str, **kw: Any) -> Message:
    """Ask the last question again. The answer being replaced is marked
    retried - the one outcome signal a user gives without being asked.

    On Claude and Kimi the engine's own session already holds the earlier
    answer, so the model sees it was asked twice. That is how those CLIs
    work; forking their sessions is not something this can do.
    """
    last = last_answer(chat)
    if last is None:
        raise ValueError("There is no answer to regenerate.")
    ledger.mark(last.executions, "retried")
    chat.messages.remove(last)
    if not chat.messages or chat.messages[-1].role != "user":
        raise ValueError("There is no question to ask again.")
    question = chat.messages.pop()
    return await _turn(chat, question.content, engine, tools, ctx,
                       model=model, **kw)


CHAT_TASK_TYPE = "unknown"         # nothing classifies a chat turn


async def _turn(chat: Chat, text: str, engine: Engine, tools: list[Tool],
                ctx: ToolContext, *, model: str, **kw: Any) -> Message:
    hosted = claude_code.is_claude(model) or kimimod.is_kimi(model)
    plan = plan_context(CHAT_TASK_TYPE, "claude" if hosted else "ollama")
    with ledger.task(session_id=chat.id, task_type=CHAT_TASK_TYPE,
                     context_strategy=plan.strategy,
                     prompt_version=(None if hosted else ledger.prompt_hash(
                         _build_system(SYSTEM, tools) if tools else SYSTEM))) as t:
        message = await _answer(chat, text, engine, tools, ctx, model=model,
                                plan=plan, **kw)
    message.executions = list(t.ids)
    save(chat)
    return message


async def _answer(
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
    plan: ContextPlan | None = None,
    on_text: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict], Awaitable[None]] | None = None,
) -> Message:
    """Compact if needed, then run the bounded tool loop."""
    chat.messages.append(Message("user", text))
    if chat.title == "New chat":
        chat.title = (text.strip().splitlines()[0] or "Chat")[:60]

    if claude_code.is_claude(model):
        return await _send_claude(chat, text, model=model, tools=tools,
                                  on_text=on_text, on_event=on_event)

    if kimimod.is_kimi(model):
        return await _send_kimi(chat, text, model=model,
                                on_text=on_text, on_event=on_event)

    # Compact BEFORE sending, never after. Discovering the prompt was too big
    # by having it silently truncated is the failure we are avoiding.
    # The summary strategy folds everything older than the last few turns
    # into notes every turn, rather than waiting for the window to fill.
    if plan is not None and plan.strategy == "summary":
        if await compact(chat, engine, model, context_window,
                         keep_recent=plan.turns * 2 + 1):
            if on_event:
                await on_event("compacting", {"turns": len(chat.messages)})

    budget = context_window - max_output_tokens - 400
    while _prompt_size(_build_messages(chat, tools, plan)) > budget:
        # Announce only a compaction that actually happened. The loop exits by
        # asking compact() to run and being told there is nothing left to fold,
        # so announcing before the attempt reports one compaction too many.
        if not await compact(chat, engine, model, context_window):
            break
        if on_event:
            await on_event("compacting", {"turns": len(chat.messages)})

    by_name = {t.spec.name: t for t in tools}
    messages = _build_messages(chat, tools, plan)

    # Before any model: is this a request that needs one at all?
    request = preroute.Request(messages=list(messages), tools=bool(tools))
    avoided = preroute.decide(request)
    if avoided is not None:
        # Sent as an event, not through on_text: on_text may be scheduled
        # for the loop's next tick, and with no model call to wait on, the
        # turn would end - and the stream close - before the text arrived.
        if on_event:
            await on_event("engine", {"engine": avoided.route_kind,
                                      "model": avoided.label})
            await on_event("text", {"t": avoided.text})
        elif on_text:
            on_text(avoided.text)
        message = Message("assistant", avoided.text, engine=avoided.route_kind,
                          model=avoided.label)
        chat.messages.append(message)
        save(chat)
        return message
    used_tools: list[dict] = []
    fail_streak: dict[str, int] = {}
    reply = ""

    for turn in range(max_tool_calls + 1):
        forced = turn == max_tool_calls
        if forced and tools:
            messages.append({"role": "user", "content": NO_TOOLS_LEFT})

        completion = await engine.chat(
            model, messages, num_ctx=context_window,
            num_predict=max_output_tokens, temperature=0.4,
            think=(chat.think and not forced), on_text=on_text)

        reply = clean_reply(completion.text)
        call = None if forced else extract_tool_call(reply)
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

    if not used_tools:
        task = ledger.current().task
        preroute.remember(request, reply, task.root_id if task else None)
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

    message = Message("assistant", result.text or result.error,
                      tools=result.tools, engine="claude",
                      model=claude_code.alias(model), cost=result.cost_usd)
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
