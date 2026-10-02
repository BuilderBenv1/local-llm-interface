"""Recording model calls without slowing them down.

Two halves:

* The call side. An engine opens a `Call` when it starts, notes the first
  token, and closes it with what it measured. Closing builds a row and drops
  it on a queue - that put is the whole cost on the hot path.

* The writer. One daemon thread owns the database connection, drains the
  queue in batches, and writes. A slow disk or a locked file delays the
  ledger, never the answer.

Context - which chat, which task, which step - travels in a context variable,
so an engine records the right parent without every caller threading ids
through its arguments. A `task()` scope makes the first call inside it the
root and every later call (tool turns, continuations, compaction) its child.
"""
from __future__ import annotations

import atexit
import contextvars
import hashlib
import queue
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from forge import config
from forge.ledger import db as dbmod

OUTCOMES = ("accepted", "retried", "escalated", "failed", "unknown")
ROUTE_KINDS = ("model", "cache", "code", "classifier")

COLUMNS = ("id", "created_at", "session_id", "parent_id", "task_type",
           "route_kind", "engine", "model", "tier", "prompt_version",
           "context_strategy", "input_tokens", "output_tokens", "cost_usd",
           "ttft_ms", "total_ms", "outcome", "done_reason", "error",
           "source_id")


def new_id() -> str:
    return uuid.uuid4().hex


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def prompt_hash(*parts: str) -> str:
    """A short, stable name for a system prompt plus template. Twelve hex
    characters is plenty to tell versions apart and short enough to read."""
    h = hashlib.sha256()
    for p in parts:
        h.update((p or "").encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:12]


# ------------------------------------------------------------------ scope --
@dataclass
class Task:
    """Collects the executions of one task, and names its root."""
    root_id: str | None = None
    ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Scope:
    session_id: str | None = None
    parent_id: str | None = None          # an explicit parent from outside
    task_type: str = "unknown"
    tier: str | None = None
    prompt_version: str | None = None
    context_strategy: str | None = None
    task: Task | None = None


_scope: contextvars.ContextVar[Scope] = contextvars.ContextVar("forge_ledger_scope",
                                                               default=Scope())


def current() -> Scope:
    return _scope.get()


@contextmanager
def scope(**fields) -> Iterator[Scope]:
    """Override scope fields for the calls inside. None means 'inherit'."""
    base = _scope.get()
    updated = replace(base, **{k: v for k, v in fields.items() if v is not None})
    token = _scope.set(updated)
    try:
        yield updated
    finally:
        _scope.reset(token)


@contextmanager
def task(**fields) -> Iterator[Task]:
    """A unit of work worth costing as one: a chat turn, a workflow step.

    Nested inside another task, the new task's root becomes a child of the
    outer one, so a step inside a run still rolls up correctly."""
    base = _scope.get()
    parent = (base.task.root_id if base.task and base.task.root_id
              else base.parent_id)
    t = Task()
    with scope(**fields, parent_id=parent, task=t):
        yield t


# ------------------------------------------------------------------- call --
class Call:
    """One model call (or avoided call), measured from open to close."""

    def __init__(self, *, engine: str | None, model: str | None,
                 route_kind: str = "model", **overrides) -> None:
        s = _scope.get()
        self.id = new_id()
        self.started = time.perf_counter()
        self.first: float | None = None
        t = s.task
        if t is not None and t.root_id is None:
            t.root_id, parent = self.id, s.parent_id
        else:
            parent = t.root_id if t is not None else s.parent_id
        if t is not None:
            t.ids.append(self.id)
        self.row: dict = {
            "id": self.id, "created_at": now_iso(),
            "session_id": s.session_id, "parent_id": parent,
            "task_type": s.task_type or "unknown", "route_kind": route_kind,
            "engine": engine, "model": model, "tier": s.tier,
            "prompt_version": s.prompt_version,
            "context_strategy": s.context_strategy,
            "outcome": "unknown",
        }
        self.row.update({k: v for k, v in overrides.items() if v is not None})
        self.closed = False

    def first_token(self) -> None:
        if self.first is None:
            self.first = time.perf_counter()

    def close(self, *, input_tokens: int | None = None,
              output_tokens: int | None = None, cost_usd: float | None = None,
              done_reason: str | None = None, error: str | None = None,
              outcome: str | None = None, **extra) -> str:
        """Finish and enqueue. Idempotent: a second close is ignored, so an
        error path and a finally can both close without double counting."""
        if self.closed:
            return self.id
        self.closed = True
        end = time.perf_counter()
        self.row.update({
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_usd": cost_usd, "done_reason": done_reason,
            "error": (error or None),
            "ttft_ms": (round((self.first - self.started) * 1000, 1)
                        if self.first is not None else None),
            "total_ms": round((end - self.started) * 1000, 1),
        })
        self.row.update({k: v for k, v in extra.items() if v is not None})
        if outcome:
            self.row["outcome"] = outcome
        elif error:
            self.row["outcome"] = "failed"
        _writer().put(("insert", self.row))
        return self.id


def record_avoided(route_kind: str, *, ms: float, done_reason: str,
                   model: str | None = None, source_id: str | None = None) -> str:
    """An avoided call: answered from cache, code or a classifier. Cost is a
    real zero here, not an unknown - nothing was billed."""
    if route_kind not in ROUTE_KINDS or route_kind == "model":
        raise ValueError(f"'{route_kind}' is not an avoided route.")
    c = Call(engine=None, model=model, route_kind=route_kind, source_id=source_id)
    c.started = time.perf_counter() - ms / 1000
    c.first = time.perf_counter()
    return c.close(input_tokens=0, output_tokens=0, cost_usd=0.0,
                   done_reason=done_reason)


def cache_put(row: dict) -> None:
    """Queue a response_cache entry. Written by the same thread, after the
    execution it points at, so the two can never disagree about order."""
    _writer().put(("cache", row))


def mark(ids: list[str] | str, outcome: str) -> None:
    """Set an outcome later, from a real signal. Only an execution whose
    outcome is still 'unknown' changes: a failure stays a failure, and the
    first verdict on a turn is the one that counts."""
    if outcome not in OUTCOMES:
        raise ValueError(f"'{outcome}' is not an outcome.")
    ids = [ids] if isinstance(ids, str) else [i for i in ids if i]
    if ids:
        _writer().put(("outcome", ids, outcome, now_iso()))


def flush(timeout: float = 5.0) -> None:
    """Block until everything queued so far is written. For tests, shutdown
    and reports that must see the latest rows - never for a model call."""
    _writer().flush(timeout)


# ----------------------------------------------------------------- writer --
class Writer:
    BATCH = 200
    INTERVAL = 0.25

    def __init__(self, path: str | Path, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.errors = 0
        self.last_error = ""

    def put(self, item: tuple) -> None:
        if not self.enabled:
            return
        if self.thread is None:
            with self.lock:
                if self.thread is None:
                    self.thread = threading.Thread(target=self._loop,
                                                   name="forge-ledger", daemon=True)
                    self.thread.start()
        self.q.put(item)

    def flush(self, timeout: float = 5.0) -> None:
        if not self.enabled or self.thread is None:
            return
        done = threading.Event()
        self.q.put(("flush", done))
        done.wait(timeout)

    def _loop(self) -> None:
        conn = dbmod.connect(self.path)
        dbmod.migrate(conn)
        while True:
            batch = [self.q.get()]
            deadline = time.monotonic() + self.INTERVAL
            while len(batch) < self.BATCH:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    batch.append(self.q.get(timeout=left))
                except queue.Empty:
                    break
            self._write(conn, batch)

    def _write(self, conn, batch: list[tuple]) -> None:
        waiters = []
        try:
            with conn:
                for item in batch:
                    kind = item[0]
                    if kind == "insert":
                        row = item[1]
                        conn.execute(
                            f"INSERT OR REPLACE INTO executions ({', '.join(COLUMNS)}) "
                            f"VALUES ({', '.join('?' for _ in COLUMNS)})",
                            tuple(row.get(c) for c in COLUMNS))
                        extra = {k: v for k, v in row.items() if k not in COLUMNS}
                        if extra:
                            sets = ", ".join(f"{k} = ?" for k in extra)
                            conn.execute(f"UPDATE executions SET {sets} WHERE id = ?",
                                         (*extra.values(), row["id"]))
                    elif kind == "outcome":
                        _, ids, outcome, at = item
                        marks = ", ".join("?" for _ in ids)
                        conn.execute(
                            f"UPDATE executions SET outcome = ?, outcome_at = ? "
                            f"WHERE outcome = 'unknown' AND id IN ({marks})",
                            (outcome, at, *ids))
                    elif kind == "cache":
                        row = item[1]
                        cols = ("key", "prompt_version", "task_type", "response",
                                "execution_id", "created_at", "expires_at")
                        conn.execute(
                            f"INSERT OR REPLACE INTO response_cache ({', '.join(cols)}) "
                            f"VALUES ({', '.join('?' for _ in cols)})",
                            tuple(row.get(c) for c in cols))
                        conn.execute("DELETE FROM response_cache WHERE expires_at < ?",
                                     (row["created_at"],))
                    elif kind == "flush":
                        waiters.append(item[1])
        except Exception as e:                                  # noqa: BLE001
            # The ledger must never take a model call down with it. Count it,
            # keep the message for /api/ledger/health, and carry on.
            self.errors += 1
            self.last_error = str(e)
        for w in waiters:
            w.set()


_WRITER: Writer | None = None
_WLOCK = threading.Lock()


def _writer() -> Writer:
    global _WRITER
    if _WRITER is None:
        with _WLOCK:
            if _WRITER is None:
                _WRITER = Writer(dbmod.DB_PATH,
                                 enabled=bool(config.get("ledger.enabled", True)))
    return _WRITER


def configure(*, path: str | Path | None = None, enabled: bool | None = None) -> Writer:
    """Point the ledger somewhere else (tests) or switch it. Flushes and
    replaces the current writer."""
    global _WRITER
    with _WLOCK:
        old = _WRITER
        if old is not None:
            old.flush()
        _WRITER = Writer(path or (old.path if old else dbmod.DB_PATH),
                         enabled=(enabled if enabled is not None else
                                  bool(config.get("ledger.enabled", True))))
    return _WRITER


def health() -> dict:
    w = _writer()
    return {"enabled": w.enabled, "path": str(w.path), "errors": w.errors,
            "last_error": w.last_error,
            "running": bool(w.thread and w.thread.is_alive())}


atexit.register(lambda: _WRITER.flush(2.0) if _WRITER else None)
