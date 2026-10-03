"""Savings against a pinned baseline, for reporting to a client.

The report answers: for these tasks, what did they cost per task, what would
they have cost against the baseline, and did quality hold? The third part is
not optional. Every saving is reported next to the acceptance rate it was
achieved at, because a cost drop bought by worse answers is not a saving.

Two kinds of baseline (see migration 005):

  model   Reprice each task's own token counts at the baseline model's list
          rates. An ESTIMATE, labelled as one: a different model would have
          used a different number of tokens, and local models count tokens
          with their own tokenizer. Only tasks whose tokens are all known can
          be repriced; the rest are counted, never guessed:
            - Kimi reports no tokens
            - a code or classifier answer has no token basis at all
            - a cache hit is repriced at the tokens of the call it reused
          The baseline's acceptance rate is what that model actually achieved
          on this task type in the same range, if it ran any - otherwise it
          is reported as not measured.

  period  The measured cost per task, and acceptance rate, over a fixed date
          range before a change. Measured, not estimated - but it compares
          two periods of work, which may not have been alike.
"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from forge import config
from forge.ledger import reports

RATES_FILE = Path(__file__).parent / "rates.json"


# ------------------------------------------------------------------ rates --
def rate_card() -> dict[str, dict]:
    data = json.loads(RATES_FILE.read_text(encoding="utf-8"))
    card = dict(data["rates"])
    card.update(config.get("rates") or {})
    return card


def rates_as_of() -> str:
    return json.loads(RATES_FILE.read_text(encoding="utf-8")).get("as_of", "")


def rates_age(today: date | None = None) -> dict:
    """How old the rate card is, and whether that is too old to trust."""
    limit = int(config.get("savings.rates_max_age_days", 60) or 60)
    try:
        age = ((today or datetime.now(timezone.utc).date())
               - date.fromisoformat(rates_as_of())).days
    except ValueError:
        return {"as_of": rates_as_of(), "age_days": None, "max_age_days": limit, "stale": True}
    return {"as_of": rates_as_of(), "age_days": age, "max_age_days": limit, "stale": age > limit}


def model_key(model: str) -> str:
    """'claude:opus' -> 'opus'. The ledger records Claude models by the alias
    the CLI was given, so baselines are matched the same way."""
    m = (model or "").strip()
    return m.split(":", 1)[1] if m.startswith("claude:") else m


def price(tokens: dict, rates: dict) -> float:
    return (tokens["input"] * rates["input"] + tokens["output"] * rates["output"]
            + tokens["cache_read"] * rates.get("cache_read", rates["input"])
            + tokens["cache_write"] * rates.get("cache_write", rates["input"])) / 1e6


# -------------------------------------------------------------- baselines --
def pin(db: sqlite3.Connection, *, task_type: str, kind: str, model: str = "",
        period_start: str = "", period_end: str = "", note: str = "") -> dict:
    """Pin a baseline for a task type, retiring any current one."""
    if not task_type:
        raise ValueError("A baseline needs a task type.")
    if kind == "model":
        key = model_key(model)
        if key not in rate_card():
            raise ValueError(f"No rates for '{model}'. Known: {', '.join(sorted(rate_card()))}. "
                             f"Add it under \"rates\" in ~/.forge/config.json.")
        fields = {"model": key}
    elif kind == "period":
        s, e = date.fromisoformat(period_start), date.fromisoformat(period_end)
        if s > e:
            raise ValueError("The baseline period starts after it ends.")
        fields = {"period_start": s.isoformat(), "period_end": e.isoformat()}
    else:
        raise ValueError("A baseline is either kind 'model' or kind 'period'.")
    now = datetime.now(timezone.utc).isoformat()
    row = {"id": uuid.uuid4().hex, "task_type": task_type, "kind": kind,
           "note": note, "created_at": now, **fields}
    with db:
        db.execute("UPDATE baselines SET retired_at = ? WHERE task_type = ? "
                   "AND retired_at IS NULL", (now, task_type))
        db.execute(f"INSERT INTO baselines ({', '.join(row)}) "
                   f"VALUES ({', '.join('?' for _ in row)})", tuple(row.values()))
    return row


def unpin(db: sqlite3.Connection, task_type: str) -> None:
    with db:
        db.execute("UPDATE baselines SET retired_at = ? WHERE task_type = ? "
                   "AND retired_at IS NULL",
                   (datetime.now(timezone.utc).isoformat(), task_type))


def baselines(db: sqlite3.Connection, include_retired: bool = False) -> list[dict]:
    sql = "SELECT * FROM baselines"
    if not include_retired:
        sql += " WHERE retired_at IS NULL"
    return [dict(r) for r in db.execute(sql + " ORDER BY task_type, created_at DESC")]


def describe(b: dict) -> str:
    if b["kind"] == "model":
        label = rate_card().get(b["model"], {}).get("label", b["model"])
        return f"everything on {label}"
    return f"measured {b['period_start']} to {b['period_end']}"


# ------------------------------------------------------------- the report --
def _token_basis(db: sqlite3.Connection, task_ids: list[str]) -> dict[str, dict | None]:
    """Per task: total tokens a baseline model would have been billed for,
    or None when any part of the task has no known token count."""
    if not task_ids:
        return {}
    marks = ", ".join("?" for _ in task_ids)
    rows = db.execute(f"""
        SELECT m.root_id, e.route_kind,
               e.input_tokens, e.output_tokens, e.cache_read_tokens, e.cache_write_tokens,
               s.input_tokens AS s_in, s.output_tokens AS s_out,
               s.cache_read_tokens AS s_cr, s.cache_write_tokens AS s_cw,
               e.source_id
        FROM task_members m
        JOIN executions e ON e.id = m.id
        LEFT JOIN executions s ON s.id = e.source_id
        WHERE m.root_id IN ({marks})""", task_ids).fetchall()
    out: dict[str, dict | None] = {t: {"input": 0, "output": 0, "cache_read": 0,
                                       "cache_write": 0} for t in task_ids}
    for r in rows:
        acc = out.get(r["root_id"])
        if acc is None:
            continue
        if r["route_kind"] == "model":
            vals = (r["input_tokens"], r["output_tokens"], r["cache_read_tokens"], r["cache_write_tokens"])
        elif r["route_kind"] == "cache" and r["source_id"]:
            vals = (r["s_in"], r["s_out"], r["s_cr"], r["s_cw"])
        else:
            out[r["root_id"]] = None          # code / classifier: nothing to reprice
            continue
        if vals[0] is None or vals[1] is None:
            out[r["root_id"]] = None          # the engine never said (Kimi)
            continue
        acc["input"] += vals[0]
        acc["output"] += vals[1]
        acc["cache_read"] += vals[2] or 0
        acc["cache_write"] += vals[3] or 0
    return out


def _acceptance(tasks: list[dict]) -> tuple[float | None, int]:
    judged = [t for t in tasks if t["final_outcome"] != "unknown"]
    if not judged:
        return None, 0
    return sum(t["final_outcome"] == "accepted" for t in judged) / len(judged), len(judged)


def _row(db, task_type: str, base: dict | None, start: str, end: str,
         fx: float | None, drop_warn: float) -> dict:
    tasks = reports.tasks(db, start, end, task_type=task_type)
    acc, judged = _acceptance(tasks)
    row = {
        "task_type": task_type, "tasks": len(tasks),
        "actual_acceptance": acc, "actual_judged": judged,
        "baseline": describe(base) if base else None,
        "baseline_kind": base["kind"] if base else None,
        "estimate": bool(base and base["kind"] == "model"),
        "compared_tasks": 0, "unknown_cost_tasks": 0, "no_token_basis_tasks": 0,
        "actual_cost_per_task": None, "actual_median_cost": None,
        "baseline_cost_per_task": None, "saving_per_task": None,
        "actual_total": None, "baseline_total": None,
        "saving_usd": None, "saving_pct": None, "saving_gbp": None,
        "baseline_acceptance": None, "baseline_judged": 0,
        "acceptance_change": None, "quality_warning": False, "note": "",
    }
    if base is None:
        row["note"] = "no baseline pinned"
        return row

    known = [t for t in tasks if not t["unknown_cost_calls"]]
    row["unknown_cost_tasks"] = len(tasks) - len(known)

    if base["kind"] == "model":
        rates = rate_card().get(base["model"])
        if rates is None:
            row["note"] = f"no rates for {base['model']}"
            return row
        basis = _token_basis(db, [t["task_id"] for t in known])
        compared = [t for t in known if basis.get(t["task_id"]) is not None]
        row["no_token_basis_tasks"] = len(known) - len(compared)
        actual = [float(t["cost_usd"] or 0.0) for t in compared]
        baseline = [price(basis[t["task_id"]], rates) for t in compared]
        on_base = [t for t in tasks if t["route_kind"] == "model"
                   and model_key(t["route"].split(":", 1)[-1]) == base["model"]]
        b_acc, b_judged = _acceptance(on_base)
        if not b_judged:
            row["note"] = (f"baseline acceptance not measured: no judged {task_type} "
                           f"tasks ran on {base['model']} in this range")
    else:
        compared = known
        actual = [float(t["cost_usd"] or 0.0) for t in compared]
        before = reports.tasks(db, base["period_start"], base["period_end"], task_type=task_type)
        before_known = [float(t["cost_usd"] or 0.0) for t in before if not t["unknown_cost_calls"]]
        per = sum(before_known) / len(before_known) if before_known else None
        baseline = [per] * len(compared) if per is not None else []
        b_acc, b_judged = _acceptance(before)
        if per is None:
            row["note"] = "no tasks of known cost in the baseline period"

    row["compared_tasks"] = len(compared)
    row["baseline_acceptance"], row["baseline_judged"] = b_acc, b_judged
    if acc is not None and b_acc is not None:
        row["acceptance_change"] = acc - b_acc
        row["quality_warning"] = (b_acc - acc) > drop_warn
    if not compared or not baseline:
        return row

    a_total, b_total = sum(actual), sum(baseline)
    row.update({
        "actual_cost_per_task": a_total / len(compared),
        "actual_median_cost": reports.percentile(actual, 0.5),
        "baseline_cost_per_task": b_total / len(compared),
        "saving_per_task": (b_total - a_total) / len(compared),
        "actual_total": a_total, "baseline_total": b_total,
        "saving_usd": b_total - a_total,
        "saving_pct": ((b_total - a_total) / b_total) if b_total else None,
        "saving_gbp": (b_total - a_total) * fx if fx else None,
    })
    return row


def report(db: sqlite3.Connection, start: str | None = None, end: str | None = None,
           task_types: list[str] | None = None) -> dict:
    lo, hi = reports.day_range(start, end)
    end_day = (date.fromisoformat(hi).toordinal() - 1)
    end_iso = date.fromordinal(end_day).isoformat()
    active = {b["task_type"]: b for b in baselines(db)}
    if not task_types:
        seen = {r[0] for r in db.execute(
            "SELECT DISTINCT task_type FROM executions WHERE parent_id IS NULL "
            "AND created_at >= ? AND created_at < ?", (lo, hi))}
        task_types = sorted(seen | set(active))
    fx = config.get("savings.gbp_per_usd")
    fx = float(fx) if fx else None
    warn = float(config.get("savings.acceptance_drop_warning", 0.05) or 0.05)
    rows = [_row(db, t, active.get(t), lo, end_iso, fx, warn) for t in task_types]

    done = [r for r in rows if r["saving_usd"] is not None]
    a_total = sum(r["actual_total"] for r in done)
    b_total = sum(r["baseline_total"] for r in done)

    def weighted(key_rate, key_n):
        pts = [(r[key_rate], r[key_n]) for r in done if r[key_rate] is not None and r[key_n]]
        n = sum(k for _, k in pts)
        return (sum(v * k for v, k in pts) / n if n else None), n

    acc, acc_n = weighted("actual_acceptance", "actual_judged")
    b_acc, b_acc_n = weighted("baseline_acceptance", "baseline_judged")
    return {
        "start": lo, "end": end_iso,
        "currency": {"gbp_per_usd": fx,
                     "note": ("GBP at the configured rate" if fx else
                              "GBP not shown: set savings.gbp_per_usd in ~/.forge/config.json")},
        "rates_as_of": rates_as_of(),
        "rates_age": rates_age(),
        "rows": rows,
        "totals": {
            "compared_tasks": sum(r["compared_tasks"] for r in done),
            "actual_total": a_total, "baseline_total": b_total,
            "saving_usd": b_total - a_total,
            "saving_pct": ((b_total - a_total) / b_total) if b_total else None,
            "saving_gbp": (b_total - a_total) * fx if fx else None,
            "actual_acceptance": acc, "actual_judged": acc_n,
            "baseline_acceptance": b_acc, "baseline_judged": b_acc_n,
            "includes_estimates": any(r["estimate"] for r in done),
            "stale_rates": any(r["estimate"] for r in done) and rates_age()["stale"],
            "quality_warnings": [r["task_type"] for r in rows if r["quality_warning"]],
        },
    }


# ---------------------------------------------------------------- exports --
CSV_COLUMNS = [
    "task_type", "baseline", "estimate", "tasks", "compared_tasks",
    "actual_cost_per_task_usd", "baseline_cost_per_task_usd", "saving_per_task_usd",
    "actual_acceptance", "baseline_acceptance", "acceptance_change", "quality_warning",
    "saving_usd", "saving_gbp", "saving_pct",
    "actual_judged", "baseline_judged", "unknown_cost_tasks", "no_token_basis_tasks", "note",
]


def to_csv(rep: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CSV_COLUMNS)
    for r in rep["rows"]:
        w.writerow([
            r["task_type"], r["baseline"] or "", "yes" if r["estimate"] else "no",
            r["tasks"], r["compared_tasks"],
            _n(r["actual_cost_per_task"], 6), _n(r["baseline_cost_per_task"], 6),
            _n(r["saving_per_task"], 6),
            _n(r["actual_acceptance"], 4), _n(r["baseline_acceptance"], 4),
            _n(r["acceptance_change"], 4), "yes" if r["quality_warning"] else "no",
            _n(r["saving_usd"], 4), _n(r["saving_gbp"], 4), _n(r["saving_pct"], 4),
            r["actual_judged"], r["baseline_judged"], r["unknown_cost_tasks"],
            r["no_token_basis_tasks"], r["note"],
        ])
    return buf.getvalue()


def _n(v, places):
    return "" if v is None else f"{v:.{places}f}"


def _money(usd, gbp):
    if usd is None:
        return "-"
    sign = "-" if usd < 0 else ""
    usd, gbp = abs(usd), (abs(gbp) if gbp is not None else None)
    # Below a pound, pennies hide the figure entirely - show it to 4 places.
    places = 2 if (gbp if gbp is not None else usd) >= 1 else 4
    if gbp is not None:
        return f"{sign}£{gbp:,.{places}f} (${usd:,.{places}f})"
    return f"{sign}${usd:,.{places}f}"


def _pct(v):
    return "not measured" if v is None else f"{v * 100:.0f}%"


def to_markdown(rep: dict, title: str = "AI cost savings") -> str:
    t = rep["totals"]
    fx = rep["currency"]["gbp_per_usd"]
    lines = [f"# {title}", "",
             f"Period: {rep['start']} to {rep['end']}", ""]
    if t["compared_tasks"]:
        up = t["saving_usd"] < 0
        usd, gbp = abs(t["saving_usd"]), (abs(t["saving_gbp"]) if t["saving_gbp"] is not None else None)
        word = "Cost increase" if up else "Saving"
        pct = (f", {abs(t['saving_pct']) * 100:.0f}% {'above' if up else 'of'} the baseline cost"
               if t["saving_pct"] is not None else "")
        lines += [
            f"**{word}: {_money(usd, gbp)}{pct}**",
            "",
            (f"Answers accepted: **{_pct(t['actual_acceptance'])}** now, against "
             f"**{_pct(t['baseline_acceptance'])}** at baseline."
             if t["baseline_acceptance"] is not None else
             f"Answers accepted: **{_pct(t['actual_acceptance'])}** now. The acceptance "
             f"rate at baseline was not measured, so this saving cannot yet be shown "
             f"to have held quality."),
            "",
        ]
        if t.get("stale_rates"):
            age = rep["rates_age"]
            old = f" ({age['age_days']} days old)" if age["age_days"] is not None else ""
            lines += [f"> The price list behind the estimates is from {age['as_of']}{old}. "
                      f"Prices may have changed since; recheck forge/ledger/rates.json "
                      f"before relying on these figures.", ""]
        if t["quality_warnings"]:
            lines += [f"> Acceptance fell against baseline for: "
                      f"{', '.join(t['quality_warnings'])}. Those savings came with "
                      f"worse answers and should be read with that in mind.", ""]
    else:
        lines += ["No tasks in this period could be compared against a baseline.", ""]

    lines += ["| Work type | Baseline | Tasks | Cost per task now | Baseline per task "
              "| Accepted now | Accepted at baseline | Saving |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rep["rows"]:
        if r["baseline"] is None:
            continue
        per_now = "-" if r["actual_cost_per_task"] is None else f"${r['actual_cost_per_task']:.4f}"
        per_base = "-" if r["baseline_cost_per_task"] is None else f"${r['baseline_cost_per_task']:.4f}"
        mark = " ⚠" if r["quality_warning"] else ""
        lines.append(
            f"| {r['task_type']}{mark} | {r['baseline']}{' (estimate)' if r['estimate'] else ''} "
            f"| {r['compared_tasks']} | {per_now} | {per_base} "
            f"| {_pct(r['actual_acceptance'])} | {_pct(r['baseline_acceptance'])} "
            f"| {_money(r['saving_usd'], r['saving_gbp'])} |")

    notes = ["\n## How these figures were worked out", ""]
    if t["includes_estimates"]:
        notes.append(f"- Baselines marked *estimate* reprice the same token counts at that "
                     f"model's published API rates (as of {rep['rates_as_of']}). A different "
                     f"model would not have used exactly the same number of tokens.")
    notes.append("- Costs for Claude are the API-equivalent figures reported by Claude Code. "
                 "Local models are counted at zero marginal cost.")
    notes.append("- \"Accepted\" is a coarse signal: the person moved on without asking "
                 "for the answer again. It is not a judgement that the answer was good, "
                 "and should not be read as a quality score.")
    excluded = sum(r["unknown_cost_tasks"] + r["no_token_basis_tasks"] for r in rep["rows"])
    if excluded:
        notes.append(f"- {excluded} {'task was' if excluded == 1 else 'tasks were'} left out "
                     f"because the cost or token count was not reported, or because it was "
                     f"answered without a model and has no token basis to reprice.")
    if fx:
        notes.append(f"- Converted at £{fx} per US dollar.")
    for r in rep["rows"]:
        if r["note"] and r["baseline"]:
            notes.append(f"- {r['task_type']}: {r['note']}.")
    return "\n".join(lines + notes) + "\n"
