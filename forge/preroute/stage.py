"""The stage itself: one entry point to ask, one to remember."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from forge import config, ledger
from forge.preroute import cache, classifier, code


@dataclass
class Request:
    """A step as it is about to be sent, before any engine is chosen."""
    messages: list[dict]                       # exactly what would be sent
    task_type: str = ""                        # "" = take it from the ledger scope
    prompt_version: str | None = None          # None = take it from the scope
    tools: bool = False                        # tools offered: side effects possible
    stateful: bool = False                     # the engine keeps its own session
    choices: list[str] = field(default_factory=list)   # a closed question's options

    def __post_init__(self) -> None:
        s = ledger.current()
        self.task_type = self.task_type or s.task_type or "unknown"
        if self.prompt_version is None:
            self.prompt_version = s.prompt_version

    @property
    def text(self) -> str:
        for m in reversed(self.messages):
            if m.get("role") == "user":
                return str(m.get("content") or "")
        return ""


@dataclass
class Answer:
    text: str
    route_kind: str                            # cache | code | classifier
    label: str                                 # which handler / backend / 'cache'
    execution_id: str = ""


def _time_sensitive(req: Request, cfg: dict) -> bool:
    pattern = cfg.get("cache", {}).get("time_sensitive") or ""
    try:
        return bool(pattern) and re.search(pattern, req.text, re.IGNORECASE) is not None
    except re.error:
        return True                            # a broken pattern caches nothing


def decide(req: Request) -> Answer | None:
    """An answer without a model, or None to carry on as before.

    A stateful engine (Claude, Kimi mid-conversation) is never answered from
    here: its own session would never see the turn, and the conversation
    would quietly diverge from what the user sees.
    """
    cfg = config.get("preroute") or {}
    if not cfg.get("enabled", True) or req.stateful:
        return None
    t0 = time.perf_counter()

    found: Answer | None = None
    source = None
    if not req.tools and not _time_sensitive(req, cfg):
        hit = cache.lookup(req, cfg.get("cache", {}))
        if hit:
            found, source = Answer(hit[0], "cache", "cache"), hit[1]
    if found is None:
        found = code.run(req, cfg.get("code", {}))
    if found is None:
        found = classifier.run(req, cfg.get("classifier", {}))
    if found is None:
        return None

    found.execution_id = ledger.record_avoided(
        found.route_kind, ms=(time.perf_counter() - t0) * 1000,
        done_reason=f"{found.route_kind}:{found.label}", model=found.label,
        source_id=source)
    return found


def remember(req: Request, response: str, execution_id: str | None) -> bool:
    """Offer a model's answer to the cache. Stored only when this task type
    is opted in, nothing about the request makes reuse unsafe, and there is
    an execution to tie it to - it is served only once that is accepted."""
    cfg = config.get("preroute") or {}
    if (not cfg.get("enabled", True) or req.stateful or req.tools
            or not execution_id or not response.strip()
            or _time_sensitive(req, cfg)):
        return False
    return cache.store(req, response, execution_id, cfg.get("cache", {}))
