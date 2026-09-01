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

import json
import logging
import re
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DB_PATH = Path.home() / ".forge" / "routing.db"
SCHEMA = Path(__file__).parent / "schema.sql"

log = logging.getLogger(__name__)

# What a model_overrides row may patch. Everything else on an engine row -
# adapter, status, lifecycle - is a decision the store's own methods manage,
# not metadata to correct.
OVERRIDABLE = frozenset({
    "context_window", "max_output_tokens", "supports_tools",
    "supports_thinking", "cost_in_per_mtok", "cost_out_per_mtok",
    "cost_per_call",
})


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
        self._overrides_logged: set[str] = set()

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
        # Overrides are applied here, at read time, and nowhere else. This is
        # the whole design: every writer - seed, discovery promotion, a manual
        # upsert - writes the engines table, and every reader comes through
        # this method, so a patch wins no matter who wrote last.
        patches = self.override_patches()
        out = []
        for r in self._db.execute(sql + " ORDER BY engine_id", args):
            row = dict(r)
            patch = patches.get(row["engine_id"])
            if patch:
                row.update(patch)
                self._log_override(row["engine_id"], patch)
            out.append(EngineRow(
                engine_id=row["engine_id"], label=row["label"],
                adapter=row["adapter"],
                context_window=row["context_window"],
                max_output_tokens=row["max_output_tokens"],
                supports_tools=bool(row["supports_tools"]),
                supports_thinking=bool(row["supports_thinking"]),
                cost_in_per_mtok=row["cost_in_per_mtok"],
                cost_out_per_mtok=row["cost_out_per_mtok"],
                cost_per_call=row["cost_per_call"],
                latency_first_ms=row["latency_first_ms"],
                tokens_per_second=row["tokens_per_second"],
                status=row["status"], replaced_by=row["replaced_by"],
                notes=row["notes"]))
        return out

    # -------------------------------------------------------------- overrides --
    def set_override(self, engine_id: str, *, note: str = "",
                     **fields: Any) -> None:
        """Patch discovered/catalogue metadata for one engine, durably.

        No FK check on engine_id: an override may be written before the model
        it corrects is discovered, and applies the moment the row appears.
        Fields not named keep any previously overridden value (merge, not
        replace), so patching a price does not un-patch a context window.
        """
        bad = set(fields) - OVERRIDABLE
        if bad:
            raise ValueError(
                f"Not overridable: {', '.join(sorted(bad))}. "
                f"Overridable fields: {', '.join(sorted(OVERRIDABLE))}.")
        if not fields:
            raise ValueError("An override needs at least one field.")
        cols: dict[str, Any] = {"engine_id": engine_id, **fields}
        if note:
            cols["note"] = note
        names = ", ".join(cols)
        marks = ", ".join("?" for _ in cols)
        assigns = ", ".join(f"{k} = excluded.{k}" for k in cols
                            if k != "engine_id")
        self._db.execute(
            f"INSERT INTO model_overrides ({names}) VALUES ({marks}) "
            f"ON CONFLICT (engine_id) DO UPDATE SET {assigns}, "
            f"updated_at = CURRENT_TIMESTAMP", tuple(cols.values()))
        self._db.commit()
        self._overrides_logged.discard(engine_id)   # re-log the new values

    def clear_override(self, engine_id: str) -> None:
        cur = self._db.execute(
            "DELETE FROM model_overrides WHERE engine_id = ?", (engine_id,))
        if cur.rowcount == 0:
            raise KeyError(f"No override exists for '{engine_id}'.")
        self._db.commit()

    def overrides(self) -> list[dict]:
        """Full override rows, for display surfaces."""
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM model_overrides ORDER BY engine_id")]

    def override_patches(self) -> dict[str, dict[str, Any]]:
        """engine_id -> {field: value} for every non-NULL overridden field."""
        return {r["engine_id"]:
                {k: r[k] for k in OVERRIDABLE if r[k] is not None}
                for r in self._db.execute("SELECT * FROM model_overrides")}

    # ------------------------------------------------------------------ MoA --
    def add_moa(self, name: str, *, reference_models: list[str],
                aggregator: str, template: str, max_parallel: int = 3) -> None:
        """Create or update one mixture config. The engine row the fleet
        sees ('moa:' || name) is registered by seed.sync like any other."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name or ""):
            raise ValueError("A mixture name is lowercase letters, digits, "
                             "- and _.")
        refs = [str(r).strip() for r in reference_models if str(r).strip()]
        if not refs:
            raise ValueError("A mixture needs at least one reference model.")
        if len(set(refs)) != len(refs):
            raise ValueError("Reference models must be distinct.")
        aggregator = str(aggregator).strip()
        if not aggregator:
            raise ValueError("A mixture needs an aggregator model.")
        nested = [m for m in [*refs, aggregator] if m.startswith("moa:")]
        if nested:
            raise ValueError(f"Single layer only: {', '.join(nested)} is "
                             f"itself a mixture and cannot be a member.")
        if "{candidates}" not in (template or ""):
            raise ValueError("The aggregation template must contain "
                             "{candidates}, where the candidate responses "
                             "are inserted.")
        if int(max_parallel) < 1:
            raise ValueError("max_parallel must be at least 1.")
        self._db.execute(
            "INSERT INTO moa_configs (name, reference_models, aggregator, "
            "template, max_parallel) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (name) DO UPDATE SET "
            "reference_models = excluded.reference_models, "
            "aggregator = excluded.aggregator, template = excluded.template, "
            "max_parallel = excluded.max_parallel, "
            "updated_at = CURRENT_TIMESTAMP",
            (name, json.dumps(refs), aggregator, template, int(max_parallel)))
        self._db.commit()

    def moa_configs(self) -> list[dict]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM moa_configs ORDER BY name")]

    def moa_config(self, name: str) -> dict | None:
        r = self._db.execute("SELECT * FROM moa_configs WHERE name = ?",
                             (name,)).fetchone()
        return dict(r) if r else None

    def remove_moa(self, name: str) -> None:
        cur = self._db.execute("DELETE FROM moa_configs WHERE name = ?",
                               (name,))
        if cur.rowcount == 0:
            raise KeyError(f"No mixture '{name}'.")
        self._db.commit()

    def log_moa_call(self, *, group_id: str, moa: str, role: str, model: str,
                     ok: bool, tokens_in: int | None = None,
                     tokens_out: int | None = None, cost: float | None = None,
                     latency_ms: float | None = None, error: str = "",
                     requested_by: str = "") -> str:
        call_id = _new_id()
        self._db.execute(
            "INSERT INTO moa_calls (call_id, group_id, moa, role, model, ok, "
            "tokens_in, tokens_out, cost, latency_ms, error, requested_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (call_id, group_id, moa, role, model, int(ok), tokens_in,
             tokens_out, cost, latency_ms, error[:500], requested_by))
        self._db.commit()
        return call_id

    def moa_calls(self, moa: str | None = None, limit: int = 60) -> list[dict]:
        sql = "SELECT * FROM moa_calls"
        args: list = []
        if moa:
            sql += " WHERE moa = ?"
            args.append(moa)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self._db.execute(sql, args)]

    def _log_override(self, engine_id: str, patch: dict[str, Any]) -> None:
        """Say, once per store instance, that a patch is in effect - loud
        enough to explain a surprising routing decision, quiet enough not to
        repeat on every read."""
        if engine_id in self._overrides_logged:
            return
        self._overrides_logged.add(engine_id)
        log.info("model override applied to %s: %s", engine_id,
                 ", ".join(f"{k}={v}" for k, v in sorted(patch.items())))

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

    # ------------------------------------------------- capability gaps ------
    def record_gap(self, *, task_type: str, reason: str, complexity: float = 0.5,
                   context_tokens: int = 0, detail: str = "") -> str:
        """Log a capability gap, deduplicated: the same task type and reason
        inside the configured window returns the existing gap rather than
        writing a twin, so a busy run cannot flood the log."""
        minutes = int(self.config().get("gap_dedup_minutes", 60))
        recent = self._db.execute(
            "SELECT gap_id FROM capability_gaps WHERE task_type = ? AND "
            "reason = ? AND created_at > datetime('now', ?) "
            "ORDER BY created_at DESC LIMIT 1",
            (task_type, reason, f"-{minutes} minutes")).fetchone()
        if recent:
            return recent["gap_id"]
        gid = _new_id()
        self._db.execute(
            "INSERT INTO capability_gaps (gap_id, task_type, reason, "
            "complexity, context_tokens, detail) VALUES (?, ?, ?, ?, ?, ?)",
            (gid, task_type, reason, complexity, context_tokens, detail[:4000]))
        self._db.commit()
        return gid

    def gaps(self, limit: int = 50) -> list[dict]:
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM capability_gaps ORDER BY created_at DESC LIMIT ?",
            (limit,))]

    def unscanned_gap_task_types(self) -> list[str]:
        """Task types with a gap newer than their newest discovery scan -
        i.e. gaps nobody has looked for candidates for yet."""
        return [r["task_type"] for r in self._db.execute(
            "SELECT g.task_type FROM capability_gaps g "
            "GROUP BY g.task_type "
            "HAVING MAX(g.created_at) > COALESCE((SELECT MAX(c.created_at) "
            "  FROM discovery_candidates c WHERE c.task_type = g.task_type), '')")]

    # ---------------------------------------------------- discovery ---------
    def add_candidate(self, *, task_type: str, repo_id: str, gap_id: str = "",
                      license: str = "", format: str = "", pick: str = "",
                      size_gb: float | None = None, downloads: int = 0,
                      likes: int = 0, updated: str = "",
                      has_benchmarks: bool = False, rank_score: float = 0.0,
                      status: str = "shortlisted", reject_reason: str = "") -> str:
        cid = _new_id()
        self._db.execute(
            "INSERT INTO discovery_candidates (candidate_id, gap_id, task_type, "
            "repo_id, license, format, pick, size_gb, downloads, likes, updated, "
            "has_benchmarks, rank_score, status, reject_reason) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, gap_id or None, task_type, repo_id, license, format, pick,
             size_gb, downloads, likes, updated, int(has_benchmarks),
             rank_score, status, reject_reason))
        self._db.commit()
        return cid

    def candidates(self, task_type: str | None = None,
                   status: str | None = None, limit: int = 50) -> list[dict]:
        sql = "SELECT * FROM discovery_candidates WHERE 1=1"
        args: list = []
        if task_type:
            sql += " AND task_type = ?"
            args.append(task_type)
        if status:
            sql += " AND status = ?"
            args.append(status)
        sql += " ORDER BY created_at DESC, rank_score DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self._db.execute(sql, args)]

    def candidate(self, candidate_id: str) -> dict | None:
        r = self._db.execute(
            "SELECT * FROM discovery_candidates WHERE candidate_id = ?",
            (candidate_id,)).fetchone()
        return dict(r) if r else None

    def set_candidate_status(self, candidate_id: str, status: str) -> None:
        self._db.execute(
            "UPDATE discovery_candidates SET status = ? WHERE candidate_id = ?",
            (status, candidate_id))
        self._db.commit()

    # ------------------------------------------------------ staging ---------
    def create_staged(self, *, candidate_id: str, repo_id: str, task_type: str,
                      ollama_tag: str, path: str, size_gb: float | None,
                      license: str) -> str:
        sid = _new_id()
        self._db.execute(
            "INSERT INTO staged_models (staged_id, candidate_id, repo_id, "
            "task_type, ollama_tag, path, size_gb, license) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (sid, candidate_id, repo_id, task_type, ollama_tag, path,
             size_gb, license))
        self._db.commit()
        return sid

    def staged(self, status: str | None = None) -> list[dict]:
        sql = "SELECT * FROM staged_models"
        args: tuple = ()
        if status:
            sql += " WHERE status = ?"
            args = (status,)
        return [dict(r) for r in
                self._db.execute(sql + " ORDER BY created_at DESC", args)]

    def staged_one(self, staged_id: str) -> dict | None:
        r = self._db.execute("SELECT * FROM staged_models WHERE staged_id = ?",
                             (staged_id,)).fetchone()
        return dict(r) if r else None

    def set_staged_status(self, staged_id: str, status: str,
                          note: str = "") -> None:
        cur = self._db.execute(
            "UPDATE staged_models SET status = ?, "
            "note = CASE WHEN ? = '' THEN note ELSE ? END, "
            "updated_at = CURRENT_TIMESTAMP WHERE staged_id = ?",
            (status, note, note, staged_id))
        if cur.rowcount == 0:
            raise KeyError(f"No staged model '{staged_id}'.")
        self._db.commit()

    def staging_footprint_gb(self) -> float:
        r = self._db.execute(
            "SELECT COALESCE(SUM(size_gb), 0) FROM staged_models "
            "WHERE status NOT IN ('promoted', 'discarded')").fetchone()
        return float(r[0])

    # --------------------------------------------------- evaluations --------
    def record_eval(self, *, phase: str, task_type: str, suite: str,
                    case_id: str, score: float, engine_id: str | None = None,
                    staged_id: str | None = None, output_sample: str = "",
                    latency_ms: float | None = None) -> str:
        eid = _new_id()
        self._db.execute(
            "INSERT INTO evaluation_log (eval_id, engine_id, staged_id, phase, "
            "task_type, suite, case_id, score, output_sample, latency_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (eid, engine_id, staged_id, phase, task_type, suite, case_id,
             score, output_sample[:500], latency_ms))
        self._db.commit()
        return eid

    def eval_mean(self, *, task_type: str, suite: str,
                  engine_id: str | None = None,
                  staged_id: str | None = None) -> tuple[int, float]:
        """(cases, mean score) for one subject on one suite."""
        col, val = (("engine_id", engine_id) if engine_id
                    else ("staged_id", staged_id))
        r = self._db.execute(
            f"SELECT COUNT(*), AVG(score) FROM evaluation_log "
            f"WHERE task_type = ? AND suite = ? AND {col} = ?",
            (task_type, suite, val)).fetchone()
        return int(r[0]), float(r[1] or 0.0)

    # ----------------------------------------------------- proposals --------
    def create_proposal(self, *, staged_id: str, task_type: str,
                        staged_score: float, baseline_engine_id: str | None,
                        baseline_score: float | None, delta: float,
                        license: str, size_gb: float | None,
                        note: str = "") -> str:
        pid = _new_id()
        self._db.execute(
            "INSERT INTO promotion_proposals (proposal_id, staged_id, task_type, "
            "staged_score, baseline_engine_id, baseline_score, delta, license, "
            "size_gb, note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (pid, staged_id, task_type, staged_score, baseline_engine_id,
             baseline_score, delta, license, size_gb, note))
        self._db.commit()
        return pid

    def proposals(self, status: str | None = "open") -> list[dict]:
        sql = "SELECT * FROM promotion_proposals"
        args: tuple = ()
        if status:
            sql += " WHERE status = ?"
            args = (status,)
        return [dict(r) for r in
                self._db.execute(sql + " ORDER BY created_at DESC", args)]

    def proposal(self, proposal_id: str) -> dict | None:
        r = self._db.execute(
            "SELECT * FROM promotion_proposals WHERE proposal_id = ?",
            (proposal_id,)).fetchone()
        return dict(r) if r else None

    def decide_proposal(self, proposal_id: str, status: str,
                        decided_by: str, note: str = "") -> None:
        if status not in ("approved", "declined"):
            raise ValueError(f"'{status}' is not a proposal decision.")
        cur = self._db.execute(
            "UPDATE promotion_proposals SET status = ?, decided_by = ?, "
            "decided_at = CURRENT_TIMESTAMP, "
            "note = CASE WHEN ? = '' THEN note ELSE ? END "
            "WHERE proposal_id = ? AND status = 'open'",
            (status, decided_by, note, note, proposal_id))
        if cur.rowcount == 0:
            raise KeyError(f"No open proposal '{proposal_id}'.")
        self._db.commit()

    # ------------------------------------------------------ licenses --------
    def allowed_licenses(self) -> set[str]:
        return {r["license"] for r in
                self._db.execute("SELECT license FROM allowed_licenses")}

    def allow_license(self, license: str, note: str = "") -> None:
        self._db.execute(
            "INSERT INTO allowed_licenses (license, note) VALUES (?, ?) "
            "ON CONFLICT (license) DO NOTHING", (license.lower(), note))
        self._db.commit()
