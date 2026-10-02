"""Cost per task: the rollup view and the aggregates over it.

What is pinned here, and why it matters:
  * a task is its root plus every descendant at any depth - nested sub-steps
    are not lost or double counted
  * an unknown cost is never summed as zero: the task is flagged, and it is
    left out of the cost medians rather than dragging them down
  * a task's outcome is its last execution's - the answer the user saw
  * acceptance and escalation rates are over judged tasks only
  * median / p90 are what a hand calculation gives
"""
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.ledger import db as ledger_db  # noqa: E402
from forge.ledger import reports  # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


db = ledger_db.connect(Path(tempfile.mkdtemp()) / "routing.db")
ledger_db.migrate(db)
n = 0


def ex(*, parent=None, day="2026-09-10", task_type="coding", route_kind="model",
       engine="ollama", model="m", cost=0.0, ms=100.0, outcome="unknown", tin=10, tout=5):
    global n
    n += 1
    eid = f"e{n:06d}"
    db.execute(
        "INSERT INTO executions (id, created_at, parent_id, task_type, route_kind, engine,"
        " model, cost_usd, total_ms, outcome, input_tokens, output_tokens)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (eid, f"{day}T12:00:{n % 60:02d}.{n:06d}+00:00", parent, task_type, route_kind,
         engine, model, cost, ms, outcome, tin, tout))
    return eid


print("rollup: depth, unknown cost, final outcome")
root = ex(cost=0.01, outcome="accepted")
child = ex(parent=root, cost=0.02, outcome="accepted")
grandchild = ex(parent=child, cost=0.03, outcome="failed")
last = ex(parent=root, cost=0.04, outcome="accepted")
db.commit()
t = {r["task_id"]: r for r in db.execute("SELECT * FROM task_costs")}[root]
check("one row for the whole tree", db.execute("SELECT COUNT(*) FROM task_costs").fetchone()[0] == 1)
check("all four calls counted", t["executions"] == 4 and t["model_calls"] == 4)
check("cost summed across depth", abs(t["cost_usd"] - 0.10) < 1e-12, str(t["cost_usd"]))
check("latency summed", t["latency_ms"] == 400)
check("final outcome is the last execution's", t["final_outcome"] == "accepted")
check("route is engine:model of the root", t["route"] == "ollama:m")

k = ex(task_type="writing", engine="kimi", model="k3", cost=None, outcome="accepted")
ex(parent=k, task_type="writing", engine="kimi", model="k3", cost=None, outcome="accepted")
db.commit()
kt = [r for r in reports.tasks(db, "2026-09-01", "2026-09-30") if r["task_id"] == k][0]
check("unknown cost is NULL, not zero", kt["cost_usd"] is None)
check("and the task says how many calls were unknown", kt["unknown_cost_calls"] == 2)

print("\naggregates by task type")
db.execute("DELETE FROM executions")
# coding: five tasks costing 1..5 cents; 3 accepted, 1 escalated, 1 still open
for i, oc in enumerate(["accepted", "accepted", "accepted", "escalated", "unknown"], 1):
    ex(task_type="coding", cost=i / 100, outcome=oc)
# writing: one known task, one unknown-cost task
ex(task_type="writing", cost=0.5, outcome="retried")
ex(task_type="writing", engine="kimi", model="k3", cost=None, outcome="accepted")
# an avoided task
ex(task_type="coding", route_kind="code", engine=None, model="arithmetic", cost=0.0,
   outcome="accepted", tin=0, tout=0)
# outside the range
ex(task_type="coding", day="2026-08-01", cost=9.0, outcome="accepted")
db.commit()

s = reports.summary(db, "2026-09-01", "2026-09-30", by="task_type")
g = {x["key"]: x for x in s["groups"]}
c = g["coding"]
check("range excludes August", c["tasks"] == 6, str(c["tasks"]))
check("median cost per task (0,1,2,3,4,5 cents -> 2.5)", abs(c["median_cost_usd"] - 0.025) < 1e-12,
      str(c["median_cost_usd"]))
check("p90 by linear interpolation (-> 4.5 cents)", abs(c["p90_cost_usd"] - 0.045) < 1e-12,
      str(c["p90_cost_usd"]))
check("acceptance over judged only (4 of 5)", c["acceptance_rate"] == 0.8 and c["judged"] == 5)
check("escalation rate (1 of 5)", c["escalation_rate"] == 0.2)
check("open tasks counted, not judged", c["unjudged"] == 1)
check("avoided task and call counted", c["avoided_tasks"] == 1 and c["avoided_calls"] == 1)
w = g["writing"]
check("unknown-cost task left out of the median, and counted",
      w["median_cost_usd"] == 0.5 and w["unknown_cost_tasks"] == 1)
check("it still counts towards acceptance", w["acceptance_rate"] == 0.5)
check("totals cover every group", s["totals"]["tasks"] == 8)

print("\naggregates by route")
s = reports.summary(db, "2026-09-01", "2026-09-30", by="route")
keys = {x["key"] for x in s["groups"]}
check("routes as engine:model or avoided kind", keys == {"ollama:m", "kimi:k3", "code"}, str(keys))

print("\nbad input")
try:
    reports.summary(db, "2026-09-30", "2026-09-01")
    check("start after end refused", False)
except ValueError:
    check("start after end refused", True)
try:
    reports.summary(db, by="colour")
    check("unknown grouping refused", False)
except ValueError:
    check("unknown grouping refused", True)
check("percentile of nothing is None", reports.percentile([], 0.5) is None)
check("percentile of one value is that value", reports.percentile([3.0], 0.9) == 3.0)

print("\na busy month (700 tasks a day) stays quick")
db.execute("DELETE FROM executions")
for day in range(1, 29):
    for i in range(700):
        r = ex(day=f"2026-09-{day:02d}", cost=0.001 * (i % 7))
        ex(parent=r, day=f"2026-09-{day:02d}", cost=0.001)
db.commit()
t0 = time.perf_counter()
s = reports.summary(db, "2026-09-01", "2026-09-30")
took = time.perf_counter() - t0
check(f"39,200 rows summarised in {took:.2f}s (under 3s)", took < 3.0 and s["totals"]["tasks"] == 19600)

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
