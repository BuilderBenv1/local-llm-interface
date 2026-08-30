"""The capability store: engines, priors, weights, decisions, outcomes.

SQLite through the standard library, at ~/.forge/routing.db, because that is
what actually exists on the machines this runs on - there is no Postgres in
this project today. The schema itself (schema.sql) is written as portable SQL
so pointing this at Postgres later is a driver swap, not a redesign.

Everything the router knows comes out of here. Nothing in the routing code
names an engine; a new engine is a row, a retired one is a status change, and
neither touches code.
"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DB_PATH = Path.home() / ".forge" / "routing.db"
SCHEMA = Path(__file__).parent / "schema.sql"


def _new_id() -> str:
    return uuid.uuid4().hex


@dataclass
class EngineRow:
    engine_id: str
    label: str
    adapter: str
    context_window: int
    max_output_tokens: int | None
    supports_tools: bool
    supports_thinking: bool
    cost_in_per_mtok: float | None
    cost_out_per_mtok: float | None
    cost_per_call: float | None
    latency_first_ms: float | None
    tokens_per_second: float | None
    status: str
    replaced_by: str | None
    notes: str


class RoutingStore:
    def __init__(self, path: str | Path = DB_PATH):
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA.read_text(encoding="utf-8"))
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    # -------------------------------------------------------------- engines --
    def upsert_engine(self, engine_id: str, *, adapter: str, context_window: int,
                      label: str = "", **fields: Any) -> None:
        """Insert or refresh an engine profile.

        Deliberately never resurrects a deprecated engine: deprecation is a
        decision a re-seed must not quietly undo.
        """
        row = self._db.execute("SELECT status FROM engines WHERE engine_id = ?",
                               (engine_id,)).fetchone()
        allowed = {"max_output_tokens", "supports_tools", "supports_thinking",
                   "cost_in_per_mtok", "cost_out_per_mtok", "cost_per_call",
                   "latency_first_ms", "tokens_per_second", "status", "notes"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"Unknown engine fields: {', '.join(sorted(bad))}")
        if row is None:
            cols = {"engine_id": engine_id, "adapter": adapter, "label": label,
                    "context_window": context_window, **fields}
            names = ", ".join(cols)
            marks = ", ".join("?" for _ in cols)
            self._db.execute(f"INSERT INTO engines ({names}) VALUES ({marks})",
                             tuple(cols.values()))
        else:
            if row["status"] == "deprecated":
                fields.pop("status", None)
            sets = {"adapter": adapter, "label": label,
                    "context_window": context_window, **fields}
            assign = ", ".join(f"{k} = ?" for k in sets)
            self._db.execute(
                f"UPDATE engines SET {assign}, updated_at = CURRENT_TIMESTAMP "
                f"WHERE engine_id = ?", (*sets.values(), engine_id))
        self._db.commit()

    def set_status(self, engine_id: str, status: str, replaced_by: str = "") -> None:
        if status not in ("enabled", "disabled", "deprecated"):
            raise ValueError(f"'{status}' is not a valid engine status.")
        extra = ", deprecated_at = CURRENT_TIMESTAMP" if status == "deprecated" else ""
        cur = self._db.execute(
            f"UPDATE engines SET status = ?, replaced_by = ?, "
            f"updated_at = CURRENT_TIMESTAMP{extra} WHERE engine_id = ?",
            (status, replaced_by or None, engine_id))
        if cur.rowcount == 0:
            raise KeyError(f"No engine '{engine_id}' is registered.")
        self._db.commit()

    def engines(self, status: str | None = None) -> list[EngineRow]:
        sql = ("SELECT engine_id, label, adapter, context_window, "
               "max_output_tokens, supports_tools, supports_thinking, "
               "cost_in_per_mtok, cost_out_per_mtok, cost_per_call, "
               "latency_first_ms, tokens_per_second, status, replaced_by, notes "
               "FROM engines")
        args: tuple = ()
        if status:
            sql += " WHERE status = ?"
            args = (status,)
        out = []
        for r in self._db.execute(sql + " ORDER BY engine_id", args):
            out.append(EngineRow(
                engine_id=r["engine_id"], label=r["label"], adapter=r["adapter"],
                context_window=r["context_window"],
                max_output_tokens=r["max_output_tokens"],
                supports_tools=bool(r["supports_tools"]),
                supports_thinking=bool(r["supports_thinking"]),
                cost_in_per_mtok=r["cost_in_per_mtok"],
                cost_out_per_mtok=r["cost_out_per_mtok"],
                cost_per_call=r["cost_per_call"],
                latency_first_ms=r["latency_first_ms"],
                tokens_per_second=r["tokens_per_second"],
                status=r["status"], replaced_by=r["replaced_by"],
                notes=r["notes"]))
        return out

    # --------------------------------------------------------- capabilities --
    def set_capability(self, engine_id: str, task_type: str, prior: float,
                       note: str = "") -> None:
        self._db.execute(
            "INSERT INTO engine_capabilities (engine_id, task_type, prior, note) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT (engine_id, task_type) DO UPDATE SET "
            "prior = excluded.prior, note = excluded.note, "
            "updated_at = CURRENT_TIMESTAMP",
            (engine_id, task_type, prior, note))
        self._db.commit()

    def prior(self, engine_id: str, task_type: str) -> float | None:
        r = self._db.execute(
            "SELECT prior FROM engine_capabilities "
            "WHERE engine_id = ? AND task_type = ?",
            (engine_id, task_type)).fetchone()
        return None if r is None else float(r["prior"])

    # ------------------------------------------------------------ vocabulary --
    def task_types(self) -> list[str]:
        return [r["name"] for r in
                self._db.execute("SELECT name FROM task_types ORDER BY name")]

    def add_task_type(self, name: str, description: str = "") -> None:
        self._db.execute(
            "INSERT INTO task_types (name, description) VALUES (?, ?) "
            "ON CONFLICT (name) DO UPDATE SET description = excluded.description",
            (name, description))
        self._db.commit()

    # ---------------------------------------------------------------- tuning --
    def weights(self) -> list[dict]:
        return [dict(r) for r in self._db.execute(
            "SELECT name, weight, complexity_bias FROM routing_weights")]

    def set_weight(self, name: str, weight: float,
                   complexity_bias: float | None = None) -> None:
        if complexity_bias is None:
            self._db.execute("UPDATE routing_weights SET weight = ? WHERE name = ?",
                             (weight, name))
        else:
            self._db.execute(
                "UPDATE routing_weights SET weight = ?, complexity_bias = ? "
                "WHERE name = ?", (weight, complexity_bias, name))
        self._db.commit()

    def config(self) -> dict[str, float]:
        return {r["name"]: float(r["value"]) for r in
                self._db.execute("SELECT name, value FROM routing_config")}

    # --------------------------------------------------------------- history --
    def record_decision(self, *, task_type: str, complexity: float,
                        context_tokens: int, engine_id: str, score: float,
                        breakdown: str, requested_by: str = "") -> str:
        did = _new_id()
        self._db.execute(
            "INSERT INTO routing_decisions (decision_id, task_type, complexity, "
            "context_tokens, engine_id, score, breakdown, requested_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (did, task_type, complexity, context_tokens, engine_id, score,
             breakdown, requested_by))
        self._db.commit()
        return did

    def record_outcome(self, *, engine_id: str, task_type: str, ok: bool,
                       decision_id: str | None = None,
                       quality: float | None = None, failure_kind: str = "",
                       detail: str = "", latency_ms: float | None = None,
                       tokens_in: int | None = None,
                       tokens_out: int | None = None,
                       cost: float | None = None) -> str:
        oid = _new_id()
        self._db.execute(
            "INSERT INTO routing_outcomes (outcome_id, decision_id, engine_id, "
            "task_type, ok, quality, failure_kind, detail, latency_ms, "
            "tokens_in, tokens_out, cost) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (oid, decision_id, engine_id, task_type, int(ok), quality,
             failure_kind, detail[:2000], latency_ms, tokens_in, tokens_out, cost))
        self._db.commit()
        return oid

    def observed(self, engine_id: str, task_type: str,
                 window: int) -> tuple[int, float, float | None]:
        """(attempts, mean quality, mean latency) over the recent window.

        Quality falls back to ok as 0/1 when no finer signal was recorded, so
        a plain failure still counts fully against the engine.
        """
        rows = self._db.execute(
            "SELECT ok, quality, latency_ms FROM routing_outcomes "
            "WHERE engine_id = ? AND task_type = ? "
            "ORDER BY created_at DESC, outcome_id DESC LIMIT ?",
            (engine_id, task_type, window)).fetchall()
        if not rows:
            return 0, 0.0, None
        qualities = [r["quality"] if r["quality"] is not None else float(r["ok"])
                     for r in rows]
        latencies = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
        mean_latency = sum(latencies) / len(latencies) if latencies else None
        return len(rows), sum(qualities) / len(qualities), mean_latency

    def failure_modes(self, engine_id: str | None = None) -> list[dict]:
        sql = ("SELECT engine_id, task_type, failure_kind, occurrences, "
               "last_seen FROM engine_failure_modes")
        args: tuple = ()
        if engine_id:
            sql += " WHERE engine_id = ?"
            args = (engine_id,)
        return [dict(r) for r in
                self._db.execute(sql + " ORDER BY occurrences DESC", args)]
