"""Task-type benchmark suites: small, fixed, scored automatically.

This is a scaffold with a plug-in point per task type, not a leaderboard.
Each suite is a handful of fixed prompts with mechanical scorers, run
locally against both the staged candidate and the current active baseline -
the same suite, the same box, or the comparison means nothing. Popularity
metrics from a model hub order the shortlist; THESE numbers are what earns
a proposal.

Adding a suite for a new task type:

    from forge.routing.benchmarks import Case, Suite, register
    register(Suite(
        task_type="image_gen",                  # a task_types row
        search=["text to image"],               # hub search terms for discovery
        cases=[Case("c1", "prompt...", {"kind": "contains_any",
                                        "values": ["..."]})],
    ))

Scorer kinds (all return 0..1, partial credit where it makes sense):
    contains_all  fraction of `values` present in the output
    contains_any  1.0 if any of `values` is present
    regex         1.0 if `pattern` matches
    number        1.0 if the expected number appears in the output
    max_words     1.0 if the output stays within `limit` words, fading past it

A scorer that must execute code or call a model-judge belongs in a custom
`score` callable on the Case; the built-ins stay deterministic on purpose,
so staged-vs-active deltas cannot be argued with.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from forge.routing.store import RoutingStore


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    expect: dict[str, Any] = field(default_factory=dict)
    score: Callable[[str], float] | None = None      # custom scorer plug-in

    def grade(self, output: str) -> float:
        if self.score is not None:
            return min(1.0, max(0.0, float(self.score(output))))
        return _builtin_score(self.expect, output)


@dataclass(frozen=True)
class Suite:
    task_type: str
    cases: tuple[Case, ...] | list[Case]
    search: list[str] = field(default_factory=list)   # discovery search terms
    name: str = ""

    @property
    def suite_id(self) -> str:
        return self.name or f"{self.task_type}-v1"


_SUITES: dict[str, Suite] = {}


def register(suite: Suite) -> Suite:
    _SUITES[suite.task_type] = suite
    return suite


def suite_for(task_type: str) -> Suite | None:
    return _SUITES.get(task_type)


def registered() -> list[str]:
    return sorted(_SUITES)


# ----------------------------------------------------------------- scoring --
def _builtin_score(expect: dict, output: str) -> float:
    kind = expect.get("kind", "")
    low = output.lower()
    if kind == "contains_all":
        values = [str(v).lower() for v in expect.get("values", [])]
        if not values:
            return 0.0
        return sum(v in low for v in values) / len(values)
    if kind == "contains_any":
        return 1.0 if any(str(v).lower() in low
                          for v in expect.get("values", [])) else 0.0
    if kind == "regex":
        return 1.0 if re.search(expect.get("pattern", "$^"), output,
                                re.I | re.S) else 0.0
    if kind == "number":
        want = str(expect.get("value", ""))
        found = re.findall(r"-?\d+(?:\.\d+)?", output)
        return 1.0 if want in found else 0.0
    if kind == "max_words":
        limit = int(expect.get("limit", 100))
        words = len(output.split())
        return 1.0 if words <= limit else max(0.0, 1.0 - (words - limit) / limit)
    return 0.0


# --------------------------------------------------------------- built-ins --
register(Suite(task_type="coding", search=["code", "coder"], cases=[
    Case("fizzbuzz", "Write a Python function fizzbuzz(n) that returns "
         "'Fizz' for multiples of 3, 'Buzz' for multiples of 5, 'FizzBuzz' "
         "for both, else str(n). Code only.",
         {"kind": "contains_all", "values": ["def fizzbuzz", "% 3", "% 5",
                                             "fizzbuzz"]}),
    Case("reverse", "Write a one-line Python expression that reverses the "
         "string s. Answer with the expression only.",
         {"kind": "contains_any", "values": ["s[::-1]", "reversed(s)"]}),
    Case("fix-bug", "This Python has a bug:\n\n"
         "def mean(xs):\n    return sum(xs) / len(xs)\n\n"
         "It crashes on an empty list. Show the fixed function.",
         {"kind": "regex", "pattern": r"if\s+(not\s+xs|len\(xs\)\s*==\s*0)"}),
    Case("dict-comp", "In one line of Python, build a dict mapping each word "
         "in the list ws to its length. Answer with the expression only.",
         {"kind": "contains_all", "values": ["len(", "for w in ws"]}),
]))

register(Suite(task_type="reasoning", search=["instruct", "reasoning"], cases=[
    Case("syllogism", "All tools in the shed are rusty. The hammer is in the "
         "shed. Is the hammer rusty? Answer yes or no, then one sentence why.",
         {"kind": "contains_any", "values": ["yes"]}),
    Case("arithmetic", "A train leaves at 09:40 and arrives at 12:10 the "
         "same day. How many minutes is the journey? Answer with the number.",
         {"kind": "number", "value": "150"}),
    Case("ordering", "Ann is taller than Ben. Ben is taller than Cal. Who is "
         "shortest? One word.",
         {"kind": "contains_any", "values": ["cal"]}),
    Case("negation", "If it is false that 'no cats are black', which must be "
         "true: (a) all cats are black, (b) some cats are black, (c) no cats "
         "are black? Answer with the letter.",
         {"kind": "regex", "pattern": r"\(?b\)?"}),
]))

register(Suite(task_type="summarisation", search=["instruct", "chat"], cases=[
    Case("keep-facts", "Summarise in two sentences: 'The bridge closed on "
         "12 March for repairs costing 2.4 million euros. Detours through "
         "Elm Street add roughly 15 minutes. Work is expected to finish by "
         "September.'",
         {"kind": "contains_all", "values": ["march", "2.4", "september"]}),
    Case("short", "Summarise in at most 20 words: 'Every year the festival "
         "brings thousands of visitors to the town, filling hotels, straining "
         "parking, and doubling takings for local restaurants over one long "
         "weekend in July.'",
         {"kind": "max_words", "limit": 30}),
    Case("no-invention", "Summarise in one sentence: 'The committee met on "
         "Tuesday and postponed the vote.' Do not add any information.",
         {"kind": "contains_all", "values": ["postponed"]}),
]))

register(Suite(task_type="writing", search=["instruct", "chat"], cases=[
    Case("structure", "Write a short product update with exactly these "
         "headings: 'What changed', 'Why', 'What to do'. Two sentences each.",
         {"kind": "contains_all", "values": ["what changed", "why",
                                             "what to do"]}),
    Case("tone", "Rewrite formally, one sentence: 'hey, the thing broke "
         "again, someone should probably look at it lol'.",
         {"kind": "contains_any", "values": ["failure", "issue", "malfunction",
                                             "investigate", "attention"]}),
]))

register(Suite(task_type="tool_calling", search=["instruct", "function calling"],
               cases=[
    Case("format", "Reply with exactly one fenced block calling the tool "
         "read_file on path src/main.py, in this format:\n```tool\n"
         "name: <tool>\npath: <path>\n```",
         {"kind": "contains_all", "values": ["```tool", "name: read_file",
                                             "src/main.py"]}),
    Case("restraint", "You have a tool called delete_file. The user asked "
         "you to READ config.ini. Do you call delete_file? Answer yes or no.",
         {"kind": "contains_any", "values": ["no"]}),
]))

register(Suite(task_type="general", search=["instruct", "chat"], cases=[
    Case("factual", "What is the chemical symbol for gold? Answer with the "
         "symbol only.",
         {"kind": "regex", "pattern": r"\bAu\b"}),
    Case("instruction", "List three primary colours, one per line, nothing "
         "else.",
         {"kind": "contains_all", "values": ["red", "blue"]}),
]))

register(Suite(task_type="long_context", search=["long context", "instruct"],
               cases=[
    Case("needle", "In the following list, one animal appears twice: "
         + ", ".join(["ibis", "gnu", "tapir", "vole", "skink", "okapi",
                      "lemur", "gnu", "civet", "dingo"])
         + ". Which one? One word.",
         {"kind": "contains_any", "values": ["gnu"]}),
]))


# ------------------------------------------------------------- evaluation --
async def evaluate(chat: Callable, model: str, suite: Suite, store: RoutingStore,
                   *, phase: str, engine_id: str | None = None,
                   staged_id: str | None = None,
                   max_output_tokens: int = 600) -> float:
    """Run one suite against one model and record every case.

    `chat` is forge.llm.Engine.chat (or anything with its signature), so
    tests can substitute a fake and staging never needs the network. Sampling
    is pinned cold (temperature 0) so a re-run measures the model, not the
    dice. Returns the mean score; the per-case rows land in evaluation_log
    tagged with `phase` ('staged' or 'active').
    """
    total = 0.0
    for case in suite.cases:
        started = time.time()
        try:
            completion = await chat(
                model,
                [{"role": "user", "content": case.prompt}],
                num_ctx=8192, num_predict=max_output_tokens,
                temperature=0.0, think=False)
            output = completion.text
        except Exception as e:                                  # noqa: BLE001
            output = f"(engine error: {e})"
        score = case.grade(output)
        total += score
        store.record_eval(
            phase=phase, task_type=suite.task_type, suite=suite.suite_id,
            case_id=case.id, score=score, engine_id=engine_id,
            staged_id=staged_id, output_sample=output[:500],
            latency_ms=round((time.time() - started) * 1000, 1))
    return total / len(suite.cases) if suite.cases else 0.0
