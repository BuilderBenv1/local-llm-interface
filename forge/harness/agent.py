"""The agent node: a bounded tool loop.

This is the one place in Forge where the model drives. It gets real autonomy -
it decides which tool to call and when it is finished - but inside a box with
hard walls: a call limit, a per-call token cap, a repetition detector, and a
forced landing where the tools are taken away and it must answer.

Everything outside this box stays deterministic. The box is also where the
context stays small: a node's loop starts empty every time, so nothing
accumulates across the workflow.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from forge import ledger, preroute
from forge.llm import Engine
from forge.routing.context import ContextPlan
from forge.tools.base import Tool, ToolContext, ToolResult, parse_args

# Fenced blocks, not JSON tool schemas. Measured across several projects: small
# quantized models produce fenced text far more reliably than well-formed tool
# JSON, and a malformed fence is still recoverable text.
# The header group allows `\`\`\`tool read_file`, which models produce often
# enough to be worth accepting rather than rejecting for a retry.
TOOL_BLOCK = re.compile(
    r"```(?:tool|TOOL)[ \t]*(?P<hdr>[^\n]*)\n(?P<body>.*?)(?:\n```|\Z)", re.DOTALL)

# The example below uses REAL tool and argument names on purpose. An earlier
# version used placeholders like "argument_one", and the model copied them
# verbatim into its calls. Small models imitate the shape of the example far
# more literally than they read the description above it.
PROTOCOL = """## How to use tools

To use a tool, reply with one fenced block and nothing else. Like this:

```tool
name: read_file
path: src/main.py
```

Another example, with a longer value:

```tool
name: write_file
path: hello.py
content: print("hello")
```

Rules:
- The first line inside the block is always `name: ` followed by the tool name.
- Every other line is one argument, written as `argument: value`.
- Use only the argument names listed for that tool above. Do not invent any.
- One tool per reply. Wait for the result before calling the next one.
- When you are finished, reply with your answer as plain text and no fenced
  block at all. That ends your turn.
- Never describe a tool call in words. Either call it, or answer."""

NO_TOOLS_LEFT = (
    "You have used all available tool calls. Give your final answer now, "
    "using what you already have. Do not call any more tools.")

REPEATING = (
    "That is the same call you just made, and it returned the same result. "
    "Try something different, or give your final answer.")

# Exact-signature matching misses the common case: the same failing command
# retried with slightly different flags. Counting consecutive failures of the
# same tool catches it.
STUCK = (
    "{tool} has now failed {n} times in a row. Stop retrying it. Read the "
    "error text above carefully - it says what is actually wrong. If a file "
    "is missing, create it first. If you cannot make progress, give your "
    "final answer describing what is incomplete.")


@dataclass
class AgentResult:
    text: str = ""
    tool_calls: int = 0
    steps: list[dict] = field(default_factory=list)
    truncated: bool = False
    hit_limit: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0


def _build_system(role_prompt: str, tools: list[Tool]) -> str:
    if not tools:
        return role_prompt
    blocks = "\n\n".join(t.spec.as_prompt_block() for t in tools)
    return f"{role_prompt}\n\n## Tools available to you\n\n{blocks}\n\n{PROTOCOL}"


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_STRAY = re.compile(r"</?think>", re.IGNORECASE)


def clean_reply(text: str) -> str:
    """Remove thinking markup that leaked into the visible answer.

    Ollama returns reasoning in a separate field, so anything here is the model
    imitating the template. On qwen3-family models `think: false` injects an
    already-closed `<think></think>` pair into the prompt, and small models
    mirror it straight back - sometimes looping on it. Strip it and move on.
    """
    text = _THINK_BLOCK.sub("", text)
    text = _THINK_STRAY.sub("", text)
    return text.strip()


def extract_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Pull the first tool call out of a reply, if there is one.

    Deliberately forgiving. Every shape below was produced by a real local
    model, and rejecting them would just burn a turn on a retry that would
    likely go the same way.
    """
    match = TOOL_BLOCK.search(text)
    if not match:
        return None
    body = match.group("body").strip()
    args = parse_args(body)
    name = str(args.pop("name", "")).strip()

    if not name:
        # `\`\`\`tool read_file` - name on the fence line.
        header = re.search(r"```(?:tool|TOOL)[ \t]+(\S+)", text)
        if header:
            name = header.group(1).strip()

    if not name and body:
        # A bare tool name on the first line, with arguments after it. Common
        # when the model drops the `name:` prefix.
        first, _, rest = body.partition("\n")
        candidate = first.strip().strip("`:")
        if candidate and " " not in candidate and ":" not in candidate:
            name = candidate
            args = parse_args(rest)

    return (name, args) if name else None


def strip_tool_calls(text: str) -> str:
    return TOOL_BLOCK.sub("", text).strip()


def _visible(messages: list[dict], context: ContextPlan | None) -> list[dict]:
    """What this turn actually sends. `trimmed` keeps the system prompt, the
    task, and the last few exchanges of the tool loop; older tool results
    stay out. Everything else sends the whole loop, as before."""
    if context is None or context.strategy != "trimmed":
        return messages
    head, loop = messages[:2], messages[2:]
    keep = context.turns * 2
    return head + (loop[-keep:] if len(loop) > keep else loop)


async def run_agent(
    engine: Engine,
    model: str,
    role_prompt: str,
    task: str,
    tools: list[Tool],
    ctx: ToolContext,
    *,
    max_tool_calls: int = 8,
    min_tool_calls: int = 0,
    max_output_tokens: int = 2048,
    context_window: int = 16384,
    temperature: float = 0.3,
    choices: list[str] | None = None,
    context: ContextPlan | None = None,
    on_text: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict], Awaitable[None]] | None = None,
) -> AgentResult:
    by_name = {t.spec.name: t for t in tools}
    messages = [
        {"role": "system", "content": _build_system(role_prompt, tools)},
        {"role": "user", "content": task},
    ]
    result = AgentResult()

    # Before any model: cache, code, or a classifier for a closed question.
    request = preroute.Request(messages=list(messages), tools=bool(tools),
                               choices=list(choices or []))
    avoided = preroute.decide(request)
    if avoided is not None:
        if on_event:
            await on_event("node.avoided", {"route": avoided.route_kind,
                                            "by": avoided.label})
        if on_text:
            on_text(avoided.text)
        result.text = avoided.text
        return result
    last_signature: str | None = None
    repeats = 0
    nudges = 0
    fail_streak: dict[str, int] = {}

    for turn in range(max_tool_calls + 1):
        forced = turn == max_tool_calls          # the landing: no tools left
        if forced and tools:
            messages.append({"role": "user", "content": NO_TOOLS_LEFT})

        completion = await engine.chat(
            model, _visible(messages, context),
            num_ctx=context_window,
            num_predict=max_output_tokens,
            temperature=temperature,
            on_text=on_text,
        )
        result.prompt_tokens += completion.prompt_tokens
        result.output_tokens += completion.output_tokens
        if completion.truncated or completion.context_wall:
            result.truncated = True

        reply = clean_reply(completion.text)
        call = None if forced else extract_tool_call(reply)

        if call is None:
            # A model that announces what it is about to do, without doing it,
            # is the single most common way an agent turn is wasted. Nudge once
            # rather than accepting an empty result.
            if (tools and not forced and result.tool_calls < min_tool_calls
                    and nudges < 1):
                nudges += 1
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": (
                    "You described what you would do but did not do it. "
                    "Call the tool now, using the fenced block format. "
                    "Do not explain first.")})
                if on_event:
                    await on_event("node.nudge", {"reason": "no tool call"})
                continue
            result.text = strip_tool_calls(reply) or reply
            result.hit_limit = forced and bool(tools)
            if not result.tool_calls and not result.truncated:
                task_scope = ledger.current().task
                preroute.remember(request, result.text,
                                  task_scope.root_id if task_scope else None)
            return result

        name, args = call
        # This turn was a tool call, not an answer, and its tokens have already
        # been streamed. Tell the UI to drop them, or the user watches raw
        # tool-call syntax type itself out before the step's real output.
        if on_event:
            await on_event("node.text.reset", {})
        tool = by_name.get(name)
        messages.append({"role": "assistant", "content": reply})

        if tool is None:
            available = ", ".join(by_name) or "none"
            messages.append({"role": "user", "content": (
                f"There is no tool called '{name}'. Available tools: {available}. "
                f"Use one of those, or give your final answer.")})
            result.steps.append({"tool": name, "ok": False, "error": "unknown tool"})
            continue

        signature = f"{name}:{sorted(args.items())}"
        if signature == last_signature:
            repeats += 1
            if repeats >= 2:
                # Step repetition is one of the most common agent failure
                # modes; break the loop rather than let it spin.
                messages.append({"role": "user", "content": REPEATING})
                last_signature = None
                repeats = 0
                continue
        else:
            repeats = 0
        last_signature = signature

        if on_event:
            await on_event("tool.start", {"tool": name, "args": args})
        try:
            outcome: ToolResult = await tool.run(args, ctx)
        except Exception as e:                                  # noqa: BLE001
            outcome = ToolResult(False, error=f"The tool failed unexpectedly: {e}")

        result.tool_calls += 1
        result.steps.append({"tool": name, "ok": outcome.ok,
                             "error": outcome.error, "args": args})
        if on_event:
            await on_event("tool.done", {"tool": name, "ok": outcome.ok,
                                         "error": outcome.error})

        remaining = max_tool_calls - result.tool_calls
        footer = f"\n\n({remaining} tool calls remaining)" if remaining <= 3 else ""
        messages.append({"role": "user",
                         "content": f"Result of {name}:\n\n{outcome.for_model()}{footer}"})

    result.hit_limit = True
    return result
