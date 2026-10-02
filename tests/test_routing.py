"""The routing loop, end to end against a real (temporary) SQLite store.

What is pinned here, and why it matters:
  * eligibility is filtered by data, and the empty case fails loudly with
    the reason per engine - never a silent default
  * recorded failures move future decisions away from the failing engine
  * complexity shifts the weighting, so easy work goes cheap and hard work
    goes capable, with no engine named anywhere in the logic
  * history survives deprecation, and the append-only tables really are
"""
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.routing import (NoEligibleEngine, Router, RoutingStore,  # noqa: E402
                           TaskSpec, complexity_of)

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


tmp = Path(tempfile.mkdtemp()) / "routing.db"
store = RoutingStore(tmp)
router = Router(store)

# Two engines with identical shapes, one tiny one. Names here are test
# fixtures, inserted as data - the router never sees them in code.
store.upsert_engine("test:alpha", adapter="fake", context_window=32768,
                    cost_per_call=0.0)
store.upsert_engine("test:beta", adapter="fake", context_window=32768,
                    cost_per_call=0.0)
store.upsert_engine("test:small", adapter="fake", context_window=2048,
                    cost_per_call=0.0)

print("complexity parsing")
check("named tier", complexity_of("high") == 0.85)
check("numeric", complexity_of(0.3) == 0.3)
check("clamped", complexity_of(7) == 1.0)
try:
    complexity_of("impossible")
    check("bad value rejected", False)
except ValueError:
    check("bad value rejected", True)

print("\neligibility")
task = TaskSpec(task_type="coding", complexity=0.5, context_tokens=8000)
d = router.route(task)
check("routes to an eligible engine", d.engine_id in ("test:alpha", "test:beta"))
check("small engine excluded by context",
      any(e["engine_id"] == "test:small" and "context window" in e["reason"]
          for e in d.breakdown["excluded"]))
check("decision was logged", bool(d.decision_id))

try:
    router.route(TaskSpec(task_type="coding", context_tokens=1_000_000))
    check("no eligible engine fails loudly", False)
except NoEligibleEngine as e:
    msg = str(e)
    check("no eligible engine fails loudly", True)
    check("error names every engine and reason",
          all(n in msg for n in ("test:alpha", "test:beta", "test:small"))
          and "context window" in msg, msg[:200])

try:
    router.route(TaskSpec(task_type="interpretive_dance"))
    check("unknown task type rejected", False)
except NoEligibleEngine as e:
    check("unknown task type rejected", "task type" in str(e))

_, excluded = router._eligible(TaskSpec(task_type="coding", adapters=("other",)))
check("adapter filter honoured",
      excluded and all("cannot be executed here" in e["reason"] for e in excluded))

print("\nself-correction from the outcome log")
first = router.route(TaskSpec(task_type="coding", context_tokens=4096))
loser = first.engine_id
other = "test:beta" if loser == "test:alpha" else "test:alpha"
for _ in range(6):
    router.record_outcome(first, ok=False, failure_kind="truncated",
                          detail="cut off mid-file")
second = router.route(TaskSpec(task_type="coding", context_tokens=4096))
check("failures push routing to the other engine", second.engine_id == other,
      f"still chose {second.engine_id}")
modes = store.failure_modes(loser)
check("failure mode appears in the log",
      any(m["failure_kind"] == "truncated" and m["occurrences"] == 6
          for m in modes))
# The failures were recorded against 'coding' only, so on 'writing' the two
# engines are still level and the deterministic tie-break picks the same one.
check("outcomes scoped per task type: other types unmoved",
      router.route(TaskSpec(task_type="writing")).engine_id == loser)

print("\ncomplexity composes with cost and capability")
store.upsert_engine("test:premium", adapter="fake", context_window=200000,
                    cost_per_call=0.10)
store.set_capability("test:premium", "reasoning", 0.9, "fixture")
store.upsert_engine("test:budget", adapter="fake", context_window=32768,
                    cost_per_call=0.0)
store.set_capability("test:budget", "reasoning", 0.55, "fixture")
# Quarantine the earlier fixtures so this comparison is clean.
store.set_status("test:alpha", "disabled")
store.set_status("test:beta", "disabled")
store.set_status("test:small", "disabled")
easy = router.route(TaskSpec(task_type="reasoning", complexity=0.2))
hard = router.route(TaskSpec(task_type="reasoning", complexity=0.85))
check("easy work routes cheap", easy.engine_id == "test:budget",
      easy.engine_id)
check("hard work routes capable", hard.engine_id == "test:premium",
      hard.engine_id)

print("\nweights are data")
store.set_weight("cost", 0.0)          # stop caring about cost entirely
easy2 = router.route(TaskSpec(task_type="reasoning", complexity=0.2))
check("retuning weights changes routing without code",
      easy2.engine_id == "test:premium", easy2.engine_id)
store.set_weight("cost", 0.5)

print("\ndeprecation keeps history")
before = store._db.execute(
    "SELECT COUNT(*) FROM routing_decisions WHERE engine_id = 'test:premium'"
).fetchone()[0]
store.set_status("test:premium", "deprecated", replaced_by="test:budget")
after_route = router.route(TaskSpec(task_type="reasoning", complexity=0.85))
check("deprecated engine no longer routable",
      after_route.engine_id != "test:premium")
after = store._db.execute(
    "SELECT COUNT(*) FROM routing_decisions WHERE engine_id = 'test:premium'"
).fetchone()[0]
check("historical decisions still reference it", before == after and before > 0)
row = [r for r in store.engines() if r.engine_id == "test:premium"][0]
check("replacement recorded", row.replaced_by == "test:budget")
try:
    store._db.execute("DELETE FROM engines WHERE engine_id = 'test:premium'")
    check("engine DELETE blocked", False)
except sqlite3.DatabaseError:
    check("engine DELETE blocked", True)

print("\nappend-only enforcement")
try:
    store._db.execute("UPDATE routing_outcomes SET ok = 1")
    check("outcome UPDATE blocked", False)
except sqlite3.DatabaseError:
    check("outcome UPDATE blocked", True)
try:
    store._db.execute("DELETE FROM routing_decisions")
    check("decision DELETE blocked", False)
except sqlite3.DatabaseError:
    check("decision DELETE blocked", True)

print("\nre-seeding never resurrects the deprecated")
store.upsert_engine("test:premium", adapter="fake", context_window=200000,
                    status="enabled")
row = [r for r in store.engines() if r.engine_id == "test:premium"][0]
check("still deprecated after upsert", row.status == "deprecated")

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
