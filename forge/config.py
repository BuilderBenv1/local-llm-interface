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
}

# Environment variable -> dotted key. "0", "false", "off" and "no" read as off.
ENV = {
    "FORGE_LEDGER": "ledger.enabled",
}


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _flag(raw: str) -> bool:
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def load(path: Path | None = None) -> dict:
    """Defaults, overlaid with the file, overlaid with the environment.

    A broken file is ignored rather than fatal: a typo in a settings file
    should not stop every model call, and the defaults are always safe.
    """
    cfg = DEFAULTS
    p = path or CONFIG_FILE
    try:
        if p.exists():
            cfg = _merge(cfg, json.loads(p.read_text(encoding="utf-8")))
    except Exception:                                           # noqa: BLE001
        pass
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
