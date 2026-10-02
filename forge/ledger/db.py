"""The connection and the migrations.

The ledger shares one SQLite file with the routing store (~/.forge/routing.db)
so a report can join executions to routing decisions without stitching two
databases together. Routing still creates its own tables from schema.sql; the
ledger's tables come from numbered files in migrations/, applied once each and
recorded in schema_migrations, so a later change is a new file rather than an
edit to one that has already run on someone's machine.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from forge.routing.store import DB_PATH

MIGRATIONS = Path(__file__).parent / "migrations"


def connect(path: str | Path = DB_PATH) -> sqlite3.Connection:
    """WAL so the background writer never blocks a reader (the UI's reports,
    the routing store) and a reader never blocks the writer."""
    p = Path(path)
    if str(p) != ":memory:":
        p.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(p), timeout=10.0, check_same_thread=False)
    db.row_factory = sqlite3.Row
    if str(p) != ":memory:":
        db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA busy_timeout = 10000")
    return db


def migrate(db: sqlite3.Connection) -> list[str]:
    """Apply every migration not yet recorded. Returns the ones applied."""
    db.execute("CREATE TABLE IF NOT EXISTS schema_migrations ("
               "name TEXT PRIMARY KEY, applied_at TEXT NOT NULL)")
    done = {r[0] for r in db.execute("SELECT name FROM schema_migrations")}
    applied = []
    for f in sorted(MIGRATIONS.glob("*.sql")):
        if f.stem in done:
            continue
        # executescript commits first and runs outside our transaction, so
        # the bookkeeping row goes inside the same script: a migration that
        # fails part-way is not recorded and runs again next time.
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            db.executescript(
                "BEGIN;\n" + f.read_text(encoding="utf-8") +
                f"\nINSERT INTO schema_migrations (name, applied_at) "
                f"VALUES ('{f.stem}', '{stamp}');\nCOMMIT;")
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        applied.append(f.stem)
    return applied
