"""Cost per task, and the aggregates over it.

Reads the task_costs view (migration 004). Percentiles are worked out here
because SQLite has no percentile function. Every number is computed over the
tasks it can honestly be computed over, and the counts that were left out
travel with it:

  * cost medians use only tasks whose every call has a known cost; tasks
    with an unknown cost (Kimi) are counted in `unknown_cost_tasks`
  * acceptance and escalation rates use only judged tasks - a final outcome
    of 'unknown' (the open last turn of every chat) is neither a success nor
    a failure, so it is counted in `unjudged` instead
"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone

GROUPINGS = ("task_type", "route")


def day_range(start: str | None, end: str | None, default_days: int = 30) -> tuple[str, str]:
    """Inclusive YYYY-MM-DD dates -> [start, end) ISO bounds, UTC."""
    today = datetime.now(timezone.utc).date()
    e = date.fromisoformat(end) if end else today
    s = date.fromisoformat(start) if start else e - timedelta(days=default_days - 1)
    if s > e:
        raise ValueError("The start date is after the end date.")
    return s.isoformat(), (e + timedelta(days=1)).isoformat()


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks; None for no data."""
    if not values:
        return None
    v = sorted(values)
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def tasks(db: sqlite3.Connection, start: str | None = None, end: str | None = None,
          *, task_type: str | None = None, route: str | None = None,
          session_id: str | None = None, limit: int | None = None) -> list[dict]:
    lo, hi = day_range(start, end)
    sql = "SELECT * FROM task_costs WHERE created_at >= ? AND created_at < ?"
    args: list = [lo, hi]
    for col, val in (("task_type", task_type), ("route", route), ("session_id", session_id)):
        if val:
            sql += f" AND {col} = ?"
            args.append(val)
    sql += " ORDER BY created_at DESC"
    if limit:
        sql += " LIMIT ?"
        args.append(int(limit))
    return [dict(r) for r in db.execute(sql, args)]


def aggregate(rows: list[dict]) -> dict:
    """The figures for one group of tasks."""
    n = len(rows)
    known = [r for r in rows if not r["unknown_cost_calls"]]
    costs = [float(r["cost_usd"] or 0.0) for r in known]
    latency = [float(r["latency_ms"] or 0.0) for r in rows]
    outcomes = [r["final_outcome"] for r in rows]
    judged = [o for o in outcomes if o != "unknown"]
    rate = (lambda name: round(judged.count(name) / len(judged), 4) if judged else None)
    return {
        "tasks": n,
        "median_cost_usd": percentile(costs, 0.5),
        "p90_cost_usd": percentile(costs, 0.9),
        "total_cost_usd": round(sum(costs), 6),
        "unknown_cost_tasks": n - len(known),
        "median_latency_ms": percentile(latency, 0.5),
        "p90_latency_ms": percentile(latency, 0.9),
        "model_calls": sum(int(r["model_calls"] or 0) for r in rows),
        "avoided_calls": sum(int(r["avoided_calls"] or 0) for r in rows),
        "avoided_tasks": sum(1 for r in rows if r["route_kind"] != "model"),
        "judged": len(judged),
        "unjudged": n - len(judged),
        "acceptance_rate": rate("accepted"),
        "escalation_rate": rate("escalated"),
        "retry_rate": rate("retried"),
        "failure_rate": rate("failed"),
    }


def summary(db: sqlite3.Connection, start: str | None = None, end: str | None = None,
            *, by: str = "task_type", task_type: str | None = None) -> dict:
    if by not in GROUPINGS:
        raise ValueError(f"Group by one of: {', '.join(GROUPINGS)}.")
    rows = tasks(db, start, end, task_type=task_type)
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[by] or "unknown", []).append(r)
    lo, hi = day_range(start, end)
    return {
        "start": lo, "end": (date.fromisoformat(hi) - timedelta(days=1)).isoformat(),
        "by": by,
        "totals": aggregate(rows),
        "groups": sorted(({"key": k, **aggregate(v)} for k, v in groups.items()),
                         key=lambda g: -g["tasks"]),
    }
