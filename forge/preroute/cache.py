"""Exact cache: the same request, seen before, answered and accepted.

The key is model-agnostic - it covers the normalised messages and the
prompt version, not which engine answered - so an answer accepted from one
model is reused whatever the dropdown says now. Only whitespace is
normalised; case and wording are meaning and stay in the key.

Reads happen on the call path, so they are one indexed lookup on a shared
connection, and are skipped entirely unless the task type is opted in.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

from forge import ledger
from forge.ledger import db as dbmod

_conn: sqlite3.Connection | None = None
_conn_path: str = ""
_lock = threading.Lock()


def key(messages: list[dict], prompt_version: str | None) -> str:
    norm = [[str(m.get("role", "")),
             re.sub(r"\s+", " ", str(m.get("content") or "")).strip()]
            for m in messages]
    blob = json.dumps({"p": prompt_version or "", "m": norm},
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def ttl_for(task_type: str, cfg: dict) -> float:
    try:
        return float((cfg.get("task_types") or {}).get(task_type) or 0)
    except (TypeError, ValueError):
        return 0.0


def _reader() -> sqlite3.Connection:
    global _conn, _conn_path
    path = ledger.health()["path"]
    if _conn is None or _conn_path != path:
        _conn, _conn_path = dbmod.connect(path), path
    return _conn


def lookup(req, cfg: dict) -> tuple[str, str] | None:
    """(response, execution id) or None."""
    if ttl_for(req.task_type, cfg) <= 0:
        return None
    k = key(req.messages, req.prompt_version)
    now = datetime.now(timezone.utc).isoformat()
    try:
        with _lock:
            row = _reader().execute(
                "SELECT c.response, c.execution_id FROM response_cache c "
                "JOIN executions e ON e.id = c.execution_id "
                "WHERE c.key = ? AND c.expires_at > ? AND e.outcome = 'accepted' "
                "ORDER BY c.created_at DESC LIMIT 1",
                (k, now)).fetchone()
    except sqlite3.Error:
        return None            # no table yet, or locked: a miss, never an error
    return (row[0], row[1]) if row else None


def store(req, response: str, execution_id: str, cfg: dict) -> bool:
    ttl = ttl_for(req.task_type, cfg)
    if ttl <= 0:
        return False
    now = datetime.now(timezone.utc)
    ledger.cache_put({
        "key": key(req.messages, req.prompt_version),
        "prompt_version": req.prompt_version, "task_type": req.task_type,
        "response": response, "execution_id": execution_id,
        "created_at": now.isoformat(),
        "expires_at": (now + timedelta(seconds=ttl)).isoformat(),
    })
    return True
