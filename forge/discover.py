"""Scanning Hugging Face and deciding, per model, whether it is worth your disk.

Three questions are asked about every candidate, in this order, because each
one can settle the matter without paying for the next:

  1. Does it physically run here?  Arithmetic against the card. Free.
  2. What is it for?               Read from the model card.
  3. Is it for *you*?              Judged against a profile of your own work.

Only the third needs a model, and by default that model is a local one. The
profile is built from your git history and your Claude transcripts, so handing
it to a hosted judge would mean sending a summary of everything you work on to
somebody else's computer. That is opt-in, per scan, and never the default.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from forge import claude_code, hub, kimi as kimimod, ledger, profile as profiles
from forge.llm import Engine

NL = chr(10)

STORE = Path.home() / ".forge" / "discover.json"
PURPOSE_FILE = Path.home() / ".forge" / "purpose.txt"

# Without this, a judge reads the profile, sees Claude Code all over it, and
# concludes that every local model is redundant - which is exactly backwards.
# The reason for running anything locally is not that it beats a hosted model;
# it is the work that must not leave the building, and the ability to measure
# one against the other. State the goal, or the judging optimises for the
# wrong thing.
DEFAULT_PURPOSE = """## Why they want local models

They already use Claude for general work and are not replacing it. Local models
are wanted for two specific jobs:

1. Work that must never reach a hosted provider - confidential client and legal
   material. For this, capability at reasonable speed on the given hardware
   matters more than being the best model available anywhere.
2. Measuring local output against Claude's on the same task.

So do not mark a model down for being weaker than Claude - that is not the
comparison. Mark it down when it duplicates something already installed, when
another model of the same size does the same job better, or when it is a
cosmetic variant of a model they already have."""


HEADING = "## Why they want local models"


def purpose() -> str:
    """What local models are actually for here. Editable, with a default."""
    try:
        text = PURPOSE_FILE.read_text(encoding="utf-8").strip()
        if text:
            return HEADING + "\n\n" + text
    except OSError:
        pass
    return DEFAULT_PURPOSE

JUDGE_SYSTEM = """You judge whether a language model is worth installing for one
specific person, whose work is described to you.

Answer in exactly this shape, three lines, nothing else:

USE: <one sentence on what this model is actually good at>
FIT: yes | no | maybe
WHY: <one sentence, addressed to them, on why it does or does not earn its place>

Be blunt. Most models are not worth installing for most people. "no" is the
right answer whenever the person already has something that does this job, or
when the model is a minor variant of a model they have. Never invent a
capability the model card does not claim."""

ANSWER = re.compile(
    r"USE:\s*(?P<use>.*?)\s*(?:\n|$).*?FIT:\s*(?P<fit>yes|no|maybe)\b.*?WHY:\s*(?P<why>.*)",
    re.I | re.S)


@dataclass
class Verdict:
    id: str
    use: str = ""
    fit: str = "unknown"           # yes | no | maybe | unknown | too big
    why: str = ""
    judged_by: str = ""            # which engine formed the opinion
    at: float = 0.0


@dataclass
class Scan:
    at: float = 0.0
    hardware: dict = field(default_factory=dict)
    models: list[dict] = field(default_factory=list)
    judged_by: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def load() -> Scan | None:
    if not STORE.exists():
        return None
    try:
        return Scan(**json.loads(STORE.read_text(encoding="utf-8")))
    except Exception:                                           # noqa: BLE001
        return None


def save(scan: Scan) -> None:
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(scan.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(STORE)


def _parse(text: str) -> tuple[str, str, str]:
    m = ANSWER.search(text or "")
    if not m:
        # A local model that ignored the format still usually said something
        # useful; keep its first line rather than throwing the turn away.
        first = (text or "").strip().splitlines()
        return ((first[0][:200] if first else ""), "unknown", "")
    return (m.group("use").strip()[:240],
            m.group("fit").strip().lower(),
            " ".join(m.group("why").split())[:240])


def _question(entry: dict, card: str, who: str) -> str:
    quants = ", ".join(f"{q['label']} {q['size_gb']}GB" for q in entry["quants"][:6])
    pick = entry.get("pick") or {}
    return (
        f"{who}\n\n"
        f"## The model\n\n"
        f"Name: {entry['id']}\n"
        f"Parameters: {entry.get('params') or 'not stated'}\n"
        f"Quantisations: {quants or 'unknown'}\n"
        f"Would run here as: {pick.get('label', 'does not fit')} "
        f"({pick.get('size_gb', '?')}GB)\n"
        f"Downloads: {entry['downloads']:,}   Likes: {entry['likes']}\n\n"
        f"## Its model card\n\n{card[:2200] or '(no card published)'}\n")


async def _judge_local(engine: Engine, model: str, question: str) -> str:
    with ledger.task(session_id="discover", task_type="model_judging",
                     prompt_version=ledger.prompt_hash(JUDGE_SYSTEM)):
        return await _judge_local_call(engine, model, question)


async def _judge_local_call(engine: Engine, model: str, question: str) -> str:
    result = await engine.chat(
        model,
        [{"role": "system", "content": JUDGE_SYSTEM},
         {"role": "user", "content": question}],
        num_ctx=8192, num_predict=260, temperature=0.2, think=False)
    return result.text


async def _judge_hosted(model: str, question: str) -> str:
    """Claude or Kimi. Neither takes a separate system prompt in one-shot
    mode, so the instructions ride in front of the question."""
    prompt = JUDGE_SYSTEM + NL + NL + question
    with ledger.task(session_id="discover", task_type="model_judging",
                     prompt_version=ledger.prompt_hash(JUDGE_SYSTEM)):
        if kimimod.is_kimi(model):
            outcome = await kimimod.send(prompt, model=model)
        else:
            outcome = await claude_code.send(prompt, model=model, allow_tools=False)
    return outcome.text or outcome.error


def is_hosted(model: str) -> bool:
    return claude_code.is_claude(model) or kimimod.is_kimi(model)


async def scan(
    engine: Engine,
    *,
    judge: str = "",                # "" or a local model name, or claude:<alias>
    limit: int = 24,
    query: str = "",
    sort: str = "trendingScore",
    include_unrunnable: bool = False,
    on_progress: Callable[[str, dict], Any] | None = None,
) -> Scan:
    """One sweep: search, size, read, judge."""
    hw = hub.hardware()
    result = Scan(at=time.time(), hardware=hw.to_dict(), judged_by=judge or "none")

    def say(stage: str, **data: Any) -> None:
        if on_progress:
            on_progress(stage, data)

    say("searching", limit=limit)
    try:
        candidates = await hub.search(limit=limit, query=query, sort=sort)
        await hub.enrich(candidates)
    except Exception as e:                                      # noqa: BLE001
        result.error = f"Hugging Face could not be reached: {e}"
        return result

    try:
        installed = await engine.installed_models()
    except Exception:                                           # noqa: BLE001
        installed = []

    have = {m.lower() for m in installed}

    def already(model_id: str) -> str:
        """Whether this repo is one of the models already pulled.

        Ollama names an imported model hf.co/<repo>:<quant>, so the repo id is
        a substring of it. Asking a model to notice that is asking it to fail
        occasionally, when string matching never does.
        """
        needle = model_id.lower()
        return next((m for m in have if needle in m), "")

    entries = [c.to_dict(hw) for c in candidates]
    entries = [e for e in entries if e["quants"]]
    if not include_unrunnable:
        # Something that cannot run here needs no opinion; it is reported with
        # the reason and costs nothing to dismiss.
        runnable = [e for e in entries if e["runnable"]]
        rejected = [e for e in entries if not e["runnable"]]
    else:
        runnable, rejected = entries, []

    for e in rejected:
        smallest = min((q["size_gb"] for q in e["quants"]), default=0)
        e["verdict"] = asdict(Verdict(
            id=e["id"], fit="too big", judged_by="arithmetic", at=time.time(),
            use="", why=(f"Smallest build is {smallest}GB against "
                         f"{hw.budget_gb:.1f}GB of usable VRAM, so every token "
                         f"would cross to system RAM.")))

    if judge and runnable:
        who = "\n\n".join([
            profiles.get().as_text(),
            purpose(),
            "## Already installed here",
            ", ".join(installed) if installed else "nothing yet",
        ])
        say("judging", n=len(runnable), judge=judge)
        gate = asyncio.Semaphore(1 if is_hosted(judge) else 2)

        async def one(entry: dict) -> None:
            mine = already(entry["id"])
            if mine:
                entry["verdict"] = asdict(Verdict(
                    id=entry["id"], fit="installed", judged_by="arithmetic",
                    at=time.time(), why=f"Already pulled, as {mine}."))
                entry["installed"] = True
                return
            async with gate:
                card = await hub.card(entry["id"])
                question = _question(entry, card, who)
                try:
                    if is_hosted(judge):
                        text = await _judge_hosted(judge, question)
                    else:
                        text = await _judge_local(engine, judge, question)
                except Exception as e:                          # noqa: BLE001
                    entry["verdict"] = asdict(Verdict(
                        id=entry["id"], fit="unknown", judged_by=judge,
                        why=f"Could not be judged: {e}", at=time.time()))
                    return
                use, fit, why = _parse(text)
                entry["verdict"] = asdict(Verdict(
                    id=entry["id"], use=use, fit=fit, why=why,
                    judged_by=judge, at=time.time()))
                say("judged", id=entry["id"], fit=fit)

        await asyncio.gather(*(one(e) for e in runnable))
    else:
        for entry in runnable:
            entry.setdefault("verdict", asdict(Verdict(
                id=entry["id"], fit="unknown", judged_by="none", at=time.time())))

    order = {"yes": 0, "maybe": 1, "unknown": 2, "installed": 3,
             "no": 4, "too big": 5}
    result.models = sorted(runnable + rejected,
                           key=lambda e: (order.get(e["verdict"]["fit"], 9),
                                          -e["downloads"]))
    save(result)
    say("done", n=len(result.models))
    return result
