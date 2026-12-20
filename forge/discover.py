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

from forge import claude_code, hub, kimi as kimimod, profile as profiles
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

# A judge that echoes the template back answers in exactly the right shape and
# fills nothing in, so the pattern above is satisfied and a model described as
# "<one sentence on what this model is actually good at>" sorts to the top of
# the list on a FIT line it never thought about. An angle-bracketed run of
# words in a field meant to hold prose is that, and nothing else.
TEMPLATE_ECHO = re.compile(r"<[A-Za-z][^>]{2,}>")
ECHO_NOTE = ("The judge returned the answer template with its placeholders "
             "unfilled, so it expressed no opinion about this model.")

# Pipelines that are not language models at all. A GGUF diffusion model is a
# ComfyUI artefact: the text encoder and VAE it needs are not in the file, and
# `ollama pull` cannot load it, so it can never be installed from here however
# a judge rates it. Note what is deliberately absent - image-text-to-text is a
# vision-language model, which is a language model, and belongs in the list.
NOT_A_LANGUAGE_MODEL = {"text-to-image", "image-to-image",
                        "unconditional-image-generation"}


@dataclass
class Verdict:
    id: str
    use: str = ""
    # yes | no | maybe | unknown | installed | too big | wrong kind
    fit: str = "unknown"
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
    use = m.group("use").strip()[:240]
    why = " ".join(m.group("why").split())[:240]
    if TEMPLATE_ECHO.search(use) or TEMPLATE_ECHO.search(why):
        return ("", "unknown", ECHO_NOTE)
    return (use, m.group("fit").strip().lower(), why)


def _not_a_language_model(entry: dict) -> bool:
    """Whether this repo holds something other than a language model.

    The pipeline the repo declares is the answer where it gives one; the tag
    list is the same claim said twice and covers the repos that do not.
    """
    if (entry.get("pipeline_tag") or "").lower() in NOT_A_LANGUAGE_MODEL:
        return True
    return bool(NOT_A_LANGUAGE_MODEL
                & {t.lower() for t in entry.get("tags") or []})


def _question(entry: dict, card: hub.Card, who: str) -> str:
    quants = ", ".join(f"{q['label']} {q['size_gb']}GB" for q in entry["quants"][:6])
    pick = entry.get("pick") or {}
    # What a repo is a quantisation *of* is the one fact separating a new model
    # from the same weights under another name, and it is not reliably in the
    # repo name: one scan returned three builds of a base already installed,
    # under names sharing not a word with it. The card's front matter has it.
    lineage = ""
    if card.base_model:
        lineage = (
            f"Quantisation of: {', '.join(card.base_model[:4])}\n"
            "If that base model is one of the installed models above, this "
            "repo is those same weights at a different size - judge it on "
            "whether the quantisation is the improvement, not the model.\n")
    return (
        f"{who}\n\n"
        f"## The model\n\n"
        f"Name: {entry['id']}\n"
        f"Parameters: {entry.get('params') or 'not stated'}\n"
        f"{lineage}"
        f"Quantisations: {quants or 'unknown'}\n"
        f"Would run here as: {pick.get('label', 'does not fit')} "
        f"({pick.get('size_gb', '?')}GB)\n"
        f"Downloads: {entry['downloads']:,}   Likes: {entry['likes']}\n\n"
        f"## Its model card\n\n{card.text[:2200] or '(no card published)'}\n")


async def _judge_local(engine: Engine, model: str, question: str) -> str:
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
    # Nothing that is not a language model reaches a judge. Asked about a
    # diffusion model a judge answers the question it was given - is this any
    # good, does it fill a gap - and can return a well-reasoned yes for a file
    # `ollama pull` will not load.
    wrong_kind = [e for e in entries if _not_a_language_model(e)]
    entries = [e for e in entries if not _not_a_language_model(e)]
    for e in wrong_kind:
        kind = e.get("pipeline_tag") or "image generation"
        # The quantisations are real and one of them would fit, which is what
        # makes this worth clearing: left alone, the page offers an Install
        # button for a file Ollama will refuse.
        e["pick"] = None
        e["runnable"] = False
        e["verdict"] = asdict(Verdict(
            id=e["id"], fit="wrong kind", judged_by="arithmetic",
            at=time.time(),
            why=(f"A {kind} model, not a language model: a ComfyUI artefact "
                 f"whose text encoder and VAE are not in the file, so "
                 f"'ollama pull' cannot load it.")))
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
            use="", why=(f"Smallest build is {smallest}GB; with the desktop "
                         f"and this model's KV cache that wants "
                         f"{smallest + hw.vram_gb - e['budget_gb']:.1f}GB of "
                         f"a {hw.vram_gb}GB card, so every token would cross "
                         f"to system RAM.")))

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
                if why == ECHO_NOTE:
                    # Worth knowing whether this is one weak judge every time
                    # or an occasional lapse, so it is named, not swallowed.
                    say("echo", id=entry["id"], judge=judge)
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
             "no": 4, "too big": 5, "wrong kind": 6}
    result.models = sorted(runnable + rejected + wrong_kind,
                           key=lambda e: (order.get(e["verdict"]["fit"], 9),
                                          -e["downloads"]))
    save(result)
    say("done", n=len(result.models))
    return result
