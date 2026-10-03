"""Savings against a pinned baseline - the numbers that go to a client.

What is pinned here, and why it matters:
  * repricing is exact arithmetic on the recorded tokens, cache tokens
    included, and is always labelled an estimate
  * a cache hit is repriced at the tokens of the call it reused
  * tasks with no token basis (Kimi, code answers) are excluded and
    counted - never priced as zero, which would inflate the saving
  * every saving carries its acceptance rate, and a quality drop is flagged
  * a measured-period baseline compares cost per task across two periods
  * pinning keeps history: the old baseline is retired, not overwritten
"""
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge import config  # noqa: E402
from forge.ledger import db as ledger_db  # noqa: E402
from forge.ledger import savings  # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


def close(a, b):
    return a is not None and abs(a - b) < 1e-9


tmp = Path(tempfile.mkdtemp())
config.CONFIG_FILE = tmp / "config.json"
config.CONFIG_FILE.write_text(json.dumps({"savings": {"gbp_per_usd": 0.8}}))
config._cache.clear()
db = ledger_db.connect(tmp / "routing.db")
ledger_db.migrate(db)
n = 0


def ex(*, parent=None, day="2026-09-10", task_type="coding", route_kind="model",
       engine="ollama", model="qwen3:8b", cost=0.0, outcome="accepted",
       tin=None, tout=None, cr=None, cw=None, source=None):
    global n
    n += 1
    eid = f"e{n:04d}"
    db.execute(
        "INSERT INTO executions (id, created_at, parent_id, task_type, route_kind, engine, model,"
        " cost_usd, total_ms, outcome, input_tokens, output_tokens, cache_read_tokens,"
        " cache_write_tokens, source_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (eid, f"{day}T10:00:{n % 60:02d}.{n:06d}+00:00", parent, task_type, route_kind,
         engine, model, cost, 100.0, outcome, tin, tout, cr, cw, source))
    return eid


# coding, on a local model: two tasks, the second with a continuation child
t1 = ex(tin=1000, tout=500)                                   # opus: 0.004 + 0.010 = 0.014
t2 = ex(tin=1500, tout=600, outcome="retried")                # with child below: 2000/1000
ex(parent=t2, tin=500, tout=400, outcome="retried")           # opus: 0.008 + 0.020 = 0.028
# a cache hit reusing t1 - repriced at t1's tokens
ex(route_kind="cache", engine=None, model="cache", cost=0.0, tin=0, tout=0, source=t1)
# a Kimi task: no tokens, no cost
ex(engine="kimi", model="k3", cost=None)
# a code answer: no token basis
ex(route_kind="code", engine=None, model="arithmetic", cost=0.0, tin=0, tout=0)
# coding on Opus itself, so the baseline's acceptance can be measured
ex(engine="claude", model="opus", cost=0.05, tin=10, tout=100, cr=9000, cw=400)
ex(engine="claude", model="opus", cost=0.05, tin=10, tout=100, cr=9000, cw=400)
# writing: August before the change, September after
ex(task_type="writing", day="2026-08-05", cost=0.10)
ex(task_type="writing", day="2026-08-06", cost=0.20)
ex(task_type="writing", cost=0.05)
ex(task_type="writing", cost=0.05, outcome="retried")
# reviewing: no baseline pinned
ex(task_type="reviewing", cost=0.01)
db.commit()

print("pinning")
try:
    savings.pin(db, task_type="coding", kind="model", model="gpt-9")
    check("a model with no rates is refused", False)
except ValueError as e:
    check("a model with no rates is refused", "No rates" in str(e))
try:
    savings.pin(db, task_type="writing", kind="period", period_start="2026-08-31",
                period_end="2026-08-01")
    check("an inverted period is refused", False)
except ValueError:
    check("an inverted period is refused", True)
savings.pin(db, task_type="coding", kind="model", model="claude:sonnet")
savings.pin(db, task_type="coding", kind="model", model="claude:opus", note="what if all Opus")
savings.pin(db, task_type="writing", kind="period", period_start="2026-08-01", period_end="2026-08-31")
active = savings.baselines(db)
history = savings.baselines(db, include_retired=True)
check("one active baseline per task type", len(active) == 2, str(len(active)))
check("the replaced baseline is retired, not lost", len(history) == 3)
check("claude: prefix normalised to the ledger's alias",
      [b for b in active if b["task_type"] == "coding"][0]["model"] == "opus")

rep = savings.report(db, "2026-09-01", "2026-09-30")
rows = {r["task_type"]: r for r in rep["rows"]}

print("\nmodel baseline: repricing")
c = rows["coding"]
check("labelled an estimate", c["estimate"] is True)
# compared: t1, t2, the cache hit, and both Opus tasks
check("five tasks compared", c["compared_tasks"] == 5, str(c["compared_tasks"]))
check("Kimi task excluded as unknown cost", c["unknown_cost_tasks"] == 1)
check("code answer excluded for no token basis", c["no_token_basis_tasks"] == 1)
opus_task = (10 * 4 + 100 * 20 + 9000 * 0.20 + 400 * 5.00) / 1e6           # 0.00584
expected_base = 0.014 + 0.028 + 0.014 + 2 * opus_task
check("baseline total = hand-repriced tokens, cache tokens at cache rates",
      close(c["baseline_total"], expected_base), f"{c['baseline_total']} vs {expected_base}")
check("actual total is the recorded cost", close(c["actual_total"], 0.10))
check("saving = baseline - actual", close(c["saving_usd"], expected_base - 0.10))
check("GBP at the configured rate", close(c["saving_gbp"], (expected_base - 0.10) * 0.8))

print("\nacceptance travels with the saving")
# coding tasks judged: t1 acc, t2 retried, cache acc, kimi acc, code acc, opus acc x2 -> 6/7
check("actual acceptance over judged tasks", close(c["actual_acceptance"], 6 / 7),
      str(c["actual_acceptance"]))
check("baseline acceptance measured on the baseline model's own tasks",
      close(c["baseline_acceptance"], 1.0) and c["baseline_judged"] == 2)
check("the change in acceptance is reported", close(c["acceptance_change"], 6 / 7 - 1))
check("a drop over the threshold is flagged", c["quality_warning"] is True)

print("\nperiod baseline: measured")
w = rows["writing"]
check("not an estimate", w["estimate"] is False)
check("baseline cost per task is August's mean", close(w["baseline_cost_per_task"], 0.15))
check("actual cost per task is September's", close(w["actual_cost_per_task"], 0.05))
check("saving over the compared tasks", close(w["saving_usd"], 0.20))
check("as a share of baseline", close(w["saving_pct"], 0.20 / 0.30))
check("acceptance now vs then", close(w["actual_acceptance"], 0.5) and close(w["baseline_acceptance"], 1.0))

print("\nno baseline, no saving")
r = rows["reviewing"]
check("listed, but with no saving", r["saving_usd"] is None and r["note"] == "no baseline pinned")
check("its acceptance is still shown", close(r["actual_acceptance"], 1.0))

print("\nexports")
md = savings.to_markdown(rep)
check("markdown leads with the saving", "**Saving:" in md)
check("and states acceptance right after it", "Answers accepted:" in md.split("|")[0])
check("estimates are labelled", "(estimate)" in md and "published API rates" in md)
check("the quality drop is called out", "Acceptance fell against baseline for: coding" in md)
check("excluded tasks are disclosed", "left out because" in md)
check("the exchange rate is printed", "£0.8 per US dollar" in md)
rows_csv = list(csv.reader(io.StringIO(savings.to_csv(rep))))
head = rows_csv[0]
check("CSV has a row per task type", len(rows_csv) == 1 + 3)
check("CSV puts acceptance beside the costs",
      head.index("actual_acceptance") == head.index("saving_per_task_usd") + 1)
check("CSV marks estimates", rows_csv[1][head.index("estimate")] in ("yes", "no"))

print("\ncosts went up")
savings.pin(db, task_type="reviewing", kind="model", model="haiku")
ex(task_type="reviewing", engine="claude", model="opus", cost=1.0, tin=10, tout=10)
db.commit()
rep2 = savings.report(db, "2026-09-01", "2026-09-30", ["reviewing"])
check("a negative saving is reported as a cost increase",
      "**Cost increase:" in savings.to_markdown(rep2))

print("\nwithout an exchange rate")
config.CONFIG_FILE.write_text("{}")
config._cache.clear()
rep3 = savings.report(db, "2026-09-01", "2026-09-30")
check("GBP is not invented", rep3["totals"]["saving_gbp"] is None
      and "set savings.gbp_per_usd" in rep3["currency"]["note"])

print("\nrate card age")
from datetime import date  # noqa: E402
fresh = savings.rates_age(date.fromisoformat(savings.rates_as_of()))
check("a fresh rate card is not stale", fresh["stale"] is False and fresh["age_days"] == 0)
old = savings.rates_age(date(2027, 1, 1))
check("past the limit it is stale", old["stale"] is True and old["age_days"] > 60)
real_age = savings.rates_age
savings.rates_age = lambda today=None: real_age(date(2027, 1, 1))
rep4 = savings.report(db, "2026-09-01", "2026-09-30")
md4 = savings.to_markdown(rep4)
savings.rates_age = real_age
check("a stale card is flagged on reports with estimates", rep4["totals"]["stale_rates"] is True)
check("and the client summary says so", "Prices may have changed since" in md4)
check("acceptance is described as a coarse signal, not quality",
      "not a judgement that the answer was good" in md4)

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
