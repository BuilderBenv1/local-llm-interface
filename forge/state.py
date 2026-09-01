"""The shared state database: one SQLite file for durable operational rows.

SQLite through the standard library at ~/.forge/state.db, the same pattern as
forge/routing/store.py and for the same reason: it is what actually exists on
the machines this runs on. state.sql is portable, idempotent DDL, so opening
the store migrates in place and pointing it at Postgres later is a driver
swap, not a redesign.

Feature modules (approvals, spill, jobs, peers) each keep their own small
store class over this connection helper; this module knows nothing about any
of them.
"""
from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

DB_PATH = Path.home() / ".forge" / "state.db"
SCHEMA = Path(__file__).parent / "state.sql"


def new_id() -> str:
    return uuid.uuid4().hex


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open (and migrate) the state database. Tests pass a temp path; real
    callers pass nothing and share DB_PATH."""
    target = Path(path) if path else DB_PATH
    if str(target) != ":memory:":
        target.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(target))
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA.read_text(encoding="utf-8"))
    db.commit()
    return db
