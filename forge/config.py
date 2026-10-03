"""Personal settings, read from ~/.forge/config.json.

Every key has a default here, so the file is optional and only needs the
values you want to change. It lives in ~/.forge beside presets and usage,
because these are choices about your machine and your spending, not part of
the project. A few switches can also be flipped from the environment, which
wins over the file, so a feature can be turned off for one run without
editing anything.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CONFIG_FILE = Path.home() / ".forge" / "config.json"

DEFAULTS: dict[str, Any] = {
    # The execution ledger: one row per model call, and per avoided call.
    "ledger": {
        "enabled": True,
    },
    # Context strategy per task type: full | trimmed | summary, with the
    # number of recent exchanges kept verbatim, e.g.
    #   {"unknown": {"strategy": "trimmed", "turns": 4}}
    # Empty means full for everything - the behaviour before this existed.
    "context": {
        "task_types": {},
    },
    # Savings reports. Costs are recorded in USD; a report shows GBP only
    # when you set the rate you want used - it is printed on every report.
    "savings": {
        "gbp_per_usd": None,
        # Flag a task type whose acceptance rate fell by more than this many
        # points against its baseline, so a cheaper-but-worse change shows.
        "acceptance_drop_warning": 0.05,
        # Warn on any estimate once forge/ledger/rates.json is older than
        # this: list prices change, and a stale card misprices a baseline.
        "rates_max_age_days": 60,
    },
    # Extra or overriding rate-card rows, USD per million tokens:
    #   {"kimi:k3": {"input": 0.6, "output": 2.5, "cache_read": 0.15, "cache_write": 0.6}}
    "rates": {},
    # The no-model route: cache, then code, then a classifier, before any
    # engine is chosen. The stage is on, but every route in it is opt-in, so
    # with these defaults nothing is answered without a model.
    "preroute": {
        "enabled": True,
        "cache": {
            # task_type -> seconds an accepted answer may be reused. Empty
            # means no caching. Chat turns are task_type "unknown".
            "task_types": {},
            # A request whose last message matches this is never cached or
            # served from cache: its right answer changes with the clock.
            "time_sensitive": (r"\b(today|tonight|tomorrow|yesterday|now|"
                               r"current(ly)?|latest|recent(ly)?|this (week|month|year)|"
                               r"news|weather|price|stock)\b"),
        },
        "code": {
            "handlers": [],          # names from forge/preroute/code.py to enable
        },
        "classifier": {
            "backend": "none",       # none | stub | anything registered later
            "min_confidence": 0.9,
        },
    },
}

# Environment variable -> dotted key. "0", "false", "off" and "no" read as off.
ENV = {
    "FORGE_LEDGER": "ledger.enabled",
    "FORGE_PREROUTE": "preroute.enabled",
}


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _flag(raw: str) -> bool:
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


_cache: dict[Path, tuple[float, dict]] = {}


def _file(p: Path) -> dict:
    """The file's contents, re-read only when it changes - config is
    consulted on the call path, and a stat is cheap where a parse is not."""
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return {}
    hit = _cache.get(p)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        data = data if isinstance(data, dict) else {}
    except Exception:                                           # noqa: BLE001
        data = {}
    _cache[p] = (mtime, data)
    return data


def load(path: Path | None = None) -> dict:
    """Defaults, overlaid with the file, overlaid with the environment.

    A broken file is ignored rather than fatal: a typo in a settings file
    should not stop every model call, and the defaults are always safe.
    """
    cfg = _merge(DEFAULTS, _file(path or CONFIG_FILE))
    for var, dotted in ENV.items():
        if var in os.environ:
            head, _, tail = dotted.partition(".")
            cfg = _merge(cfg, {head: {tail: _flag(os.environ[var])}})
    return cfg


def get(dotted: str, default: Any = None) -> Any:
    node: Any = load()
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
