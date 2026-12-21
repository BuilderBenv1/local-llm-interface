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
from functools import partial
from typing import Any, Awaitable, Callable

from forge import moa, spill
from forge.llm import Engine
from forge.tools.base import Tool, ToolContext, ToolResult, parse_args

# Fenced blocks, not JSON tool schemas. Measured across several projects: small
# quantized models produce fenced text far more reliably than well-formed tool
# JSON, and a malformed fence is still recoverable text.
# The header group allows `\`\`\`tool read_file`, which models produce often
# enough to be worth accepting rather than rejecting for a retry.
# Matched to the closing fence or the end of the reply, with header and body
# split afterwards. A regex that demanded a newline after `tool` failed on the
# whole-block-on-one-line shape, and an unparsed block reads as a final answer -
# which silently ends a build node that was only describing what it would do.
TOOL_BLOCK = re.compile(
    r"```(?:tool|TOOL)[ \t]*(?P<content>.*?)(?:```|\Z)", re.DOTALL)

# Redefined rather than edited in place: the original pattern went through an
# escaping layer, so its exact bytes are not worth matching. This version takes
# the whole block body and normalises it afterwards instead of requiring a
# newline after `tool`.
TOOL_BLOCK = re.compile(
    r"```(?:tool|TOOL)[ \t]*(?P<inner>.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)

_ARG_KEYS = ("name", "path", "content", "old_text", "new_text", "command",
             "pattern", "query", "url", "args", "shell", "timeout", "glob",
             "max_bytes", "start_line", "end_line", "body", "headers",
             "method", "message", "child_id", "tool")

# Argument names worth cutting a single-line call on. Literal on purpose:
# guessing at arbitrary `key:` pairs would slice a `content:` body in half.
_ONE_LINE_SPLIT = re.compile(
    r"(?<=\s)(?=(?:%s)\s*:)" % "|".join(_ARG_KEYS), re.IGNORECASE)


def _block_body(match) -> str:
    """Normalise a captured block into `key: value` lines.

    Two shapes break the line-based argument parser and both were produced by
    real models: the whole call written on the fence line, and a real newline
    written as the two characters `\\n` because the call was copied out of a
    script. Both are repaired here rather than bounced back for a retry that
    would very likely go the same way.
    """
    inner = (match.group("inner") or "").strip()
    if "\\n" in inner and "\n" not in inner:
        inner = inner.replace("\\n", "\n")
    if "\n" not in inner:
        parts = [p.strip() for p in _ONE_LINE_SPLIT.split(inner) if p.strip()]
        first = parts[0].split(":", 1)[0].strip().lower() if parts else ""
        if len(parts) > 1 and first == "name":
            inner = "\n".join(parts)
    return inner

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
# A build node that reads for twenty turns and lands having written nothing
# has done no work, and the `changed` gate then fails the run with nothing to
# explain it. These make "you must actually edit something" a property of the
# loop instead of a hope in the prompt.
WRITE_TOOLS = frozenset({"write_file", "edit_file"})
WRITE_GRACE = 8          # extra turns granted while nothing has been written
READ_BUDGET = 6          # turns of reading before the first "now write" push

READ_LEFT = (
    "You have read enough to start. Make the first edit now, then read only "
    "the lines you still need. Do not survey the rest of the project.")

WRITE_LEFT = (
    "You have used your tool budget and have not changed a file yet. Write "
    "now. Use edit_file with old_text copied exactly from what read_file "
    "gave you, or write_file for a path that does not exist yet. Do not read "
    "anything else unless an edit fails.")

WRITE_NUDGE = (
    "You have not changed any file yet. Do not describe the work - do it. "
    "Call edit_file or write_file now, using the fenced block format. "
    "Do not explain first.")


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
    stopped: bool = False            # terminated from outside, text is partial
    prompt_tokens: int = 0
    output_tokens: int = 0


@dataclass
class AgentControl:
    """A live handle into a running loop, for delegation.

    Everything lands at a turn boundary - the loop never interrupts a
    completion in flight. steer messages are injected before the next
    request; stop ends the loop with whatever partial output exists; the
    counters and partial are the loop reporting outward, so an orchestrator
    can see cost and progress while the child is still going.
    """
    steer: list[str] = field(default_factory=list)
    stop: bool = False
    partial: str = ""
    tokens_in: int = 0
    tokens_out: int = 0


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
    body = match.group("content").strip()
    if "\n" not in body and re.search(r"\s[A-Za-z_]\w*:\s", body):
        # Everything on one line: split on the ` key: ` boundaries so the same
        # one-argument-per-line parser still applies.
        body = re.sub(r"\s+(?=[A-Za-z_][A-Za-z0-9_]*:\s)", "\n", body)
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


def extract_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    """Pull the first tool call out of a reply, if there is one.

    Redefined here rather than edited in place. Deliberately forgiving: every
    shape below was produced by a real local model, and rejecting them would
    just burn a turn on a retry that would likely go the same way.
    """
    match = TOOL_BLOCK.search(text)
    if not match:
        return None
    body = _block_body(match)
    args = parse_args(body)
    name = str(args.pop("name", "")).strip()

    if not name:
        header = re.search(r"```(?:tool|TOOL)[ \t]+(\S+)", text, re.IGNORECASE)
        if header:
            name = header.group(1).strip().strip("`:")

    if not name and body:
        first, _, rest = body.partition("\n")
        candidate = first.strip().strip("`:")
        if candidate and " " not in candidate and ":" not in candidate:
            name = candidate
            args = parse_args(rest)

    return (name, args) if name else None


def strip_tool_calls(text: str) -> str:
    return TOOL_BLOCK.sub("", text).strip()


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
    require_writes: bool = False,
    max_output_tokens: int = 4096,
    context_window: int = 16384,
    temperature: float = 0.3,
    on_text: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict], Awaitable[None]] | None = None,
    control: AgentControl | None = None,
) -> AgentResult:
    chat_call = engine.chat
    if moa.is_moa(model):
        # The mixture is a facade for plain completions. A tool turn bypasses
        # it - a committee cannot share one tool loop - and goes to the
        # aggregator model alone, exactly as configured.
        config = moa.config_for(model)
        if tools:
            model = config["aggregator"]
            if moa.hosted(model) or moa.is_moa(model):
                raise RuntimeError(
                    f"'{moa.PREFIX}{config['name']}' cannot take tool-calling "
                    f"steps here: its aggregator '{model}' is not a local "
                    f"model. Pin a local model on this step, or drop its "
                    f"tools.")
        else:
            chat_call = partial(moa.chat, engine, requested_by=ctx.run_id)

    by_name = {t.spec.name: t for t in tools}
    if tools:
        # Callable but not advertised: the spillover stub teaches its use at
        # the moment a stored result exists, and until then one more tool
        # would only dilute tool selection on small models.
        by_name.setdefault("fetch_stored_result", spill.FetchStoredResult())
    messages = [
        {"role": "system", "content": _build_system(role_prompt, tools)},
        {"role": "user", "content": task},
    ]
    result = AgentResult()
    last_signature: str | None = None
    repeats = 0
    nudges = 0
    fail_streak: dict[str, int] = {}

    mangled_nudges = 0
    writes = 0
    read_nagged = False
    grace = WRITE_GRACE if require_writes else 0
    hard_limit = max_tool_calls + grace

    for turn in range(hard_limit + 1):
        if control is not None:
            if control.stop:
                result.text = result.text or control.partial
                result.stopped = True
                return result
            while control.steer:
                messages.append({"role": "user", "content": (
                    "[Course correction from your orchestrator - take it "
                    "into account before continuing]\n"
                    + control.steer.pop(0))})
        forced = turn == max_tool_calls          # the landing: no tools left
        forced = turn >= max_tool_calls
        if forced and require_writes and writes == 0 and turn < hard_limit:
            forced = False
            if turn == max_tool_calls:
                messages.append({"role": "user", "content": WRITE_LEFT})
        elif (require_writes and writes == 0 and not read_nagged
                and READ_BUDGET <= turn < max_tool_calls):
            read_nagged = True
            messages.append({"role": "user", "content": READ_LEFT})
        if forced and tools:
            messages.append({"role": "user", "content": NO_TOOLS_LEFT})

        # Fakes and third-party engines may not implement info().
        info = await engine.info(model) if hasattr(engine, "info") else None
        caps = getattr(info, "capabilities", None) or ()
        # Only the plain engine takes native tools. chat_call is moa.chat for
        # moa models, whose signature differs, so those keep the fences.
        plain = getattr(getattr(chat_call, "func", chat_call), "__self__", None) is engine
        native = ([t.spec.to_native_schema() for t in tools]
                  if plain and tools and "tools" in caps else None)
        completion = await chat_call(
            model, messages,
            num_ctx=context_window,
            num_predict=max_output_tokens,
            temperature=temperature,
            on_text=on_text,
            **({"tools": native} if native else {}),
        )
        result.prompt_tokens += completion.prompt_tokens
        result.output_tokens += completion.output_tokens
        if completion.truncated or completion.context_wall:
            result.truncated = True

        reply = clean_reply(completion.text)
        if control is not None:
            control.tokens_in = result.prompt_tokens
            control.tokens_out = result.output_tokens
            visible = strip_tool_calls(reply)
            if visible:
                control.partial = visible
        # Native tool_calls are {"name", "args"} dicts; the fenced parser
        # returns a tuple. Normalise to the tuple the loop unpacks.
        call = None
        if not forced:
            calls = getattr(completion, "tool_calls", None) or []
            if calls:
                first = calls[0]
                call = (first.get("name", ""), first.get("args") or {})
            else:
                call = extract_tool_call(reply)

        if call is None and not forced and "```tool" in reply.lower() and nudges < 1:
            # It did emit a block, it just did not parse. Ending the node here
            # accepts a description as if it were the work.
            nudges += 1
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": (
                "That fenced block did not parse. Put the tool name on its own "
                "line as `name: <tool>`, then one argument per line, and send "
                "it again with nothing else.")})
            if on_event:
                await on_event("node.nudge", {"reason": "unparsed fenced block"})
            continue

        if call is None:
            # A model that announces what it is about to do, without doing it,
            # is the single most common way an agent turn is wasted. Nudge once
            # rather than accepting an empty result.
            mangled = "```tool" in reply.lower()
            if tools and not forced and mangled and mangled_nudges < 2:
                mangled_nudges += 1
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": (
                    "Your fenced block did not parse. Send it again with the "
                    "first line exactly `name: <tool>`, one argument per "
                    "line, and nothing outside the block.")})
                if on_event:
                    await on_event("node.nudge", {"reason": "unparsed block"})
                continue

            starving = require_writes and writes == 0 and not forced
            if (tools and not forced and nudges < 1
                    and (starving or result.tool_calls < min_tool_calls)):
                nudges += 1
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": (
                    WRITE_NUDGE if starving else
                    "You described what you would do but did not do it. "
                    "Call the tool now, using the fenced block format. "
                    "Do not explain first.")})
                if on_event:
                    await on_event("node.nudge", {
                        "reason": "no write" if starving else "no tool call"})
                continue
            result.text = strip_tool_calls(reply) or reply
            result.hit_limit = forced and bool(tools)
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
        if outcome.ok and name in WRITE_TOOLS:
            writes += 1
        result.steps.append({"tool": name, "ok": outcome.ok,
                             "error": outcome.error, "args": args})
        if on_event:
            await on_event("tool.done", {"tool": name, "ok": outcome.ok,
                                         "error": outcome.error})

        remaining = max_tool_calls - result.tool_calls
        footer = f"\n\n({remaining} tool calls remaining)" if remaining <= 3 else ""
        rendered = spill.render(outcome, name, ctx)
        parts = [f"Result of {name}:", "", rendered]
        if completion.truncated and name in ("write_file", "edit_file"):
            # The call was parsed out of a reply that ran out of continuation
            # budget, so its content may stop mid-file. The syntax gate catches
            # that in Python but not in prose or YAML, so say it outright.
            parts += ["", "That reply was cut off before it finished. Check the "
                          "file is complete, and make smaller edits."]
            if on_event:
                await on_event("node.warning",
                               {"message": "reply truncated mid-call"})
        # Consecutive failures of the same tool. Exact-signature matching in the
        # repetition detector misses a command retried with different flags,
        # which is the common shape.
        fail_streak[name] = 0 if outcome.ok else fail_streak.get(name, 0) + 1
        if fail_streak[name] >= 3:
            parts += ["", STUCK.format(tool=name, n=fail_streak[name])]
            fail_streak[name] = 0
            if on_event:
                await on_event("node.stuck", {"tool": name})
        messages.append({"role": "user",
                         "content": "\n".join(parts) + footer})

    result.hit_limit = True
    return result
