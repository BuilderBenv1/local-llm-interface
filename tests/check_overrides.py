"""model_overrides: a person's row beats discovered metadata, always.

What is pinned here, and why it matters:
  * an override is applied at read time, so a re-seed or discovery refresh
    that rewrites the engines table cannot undo it - "last" is structural
  * a patch written before its model is discovered still applies the day
    the model lands
  * application is logged, once per store instance, not once per read
  * unknown fields are refused with the list of what is overridable
"""
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.routing import Router, RoutingStore, TaskSpec           # noqa: E402
from forge.routing.store import OVERRIDABLE                        # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + detail}")
    if not ok:
        fails.append(label)


tmp = Path(tempfile.mkdtemp()) / "routing.db"
store = RoutingStore(tmp)
store.upsert_engine("test:model", adapter="fake", context_window=8192,
                    cost_per_call=0.0)

records = []
handler = logging.Handler()
handler.emit = lambda r: records.append(r.getMessage())
logging.getLogger("forge.routing.store").addHandler(handler)
logging.getLogger("forge.routing.store").setLevel(logging.INFO)

print("an override patches what discovery reported")
store.set_override("test:model", context_window=131072, supports_tools=1,
                   note="vendor card is wrong")
row = [r for r in store.engines() if r.engine_id == "test:model"][0]
check("context window patched", row.context_window == 131072,
      str(row.context_window))
check("capability flag patched", row.supports_tools is True)

print("\napplied last: a re-seed cannot write around it")
store.upsert_engine("test:model", adapter="fake", context_window=8192,
                    supports_tools=0)                  # discovery refresh
row = [r for r in store.engines() if r.engine_id == "test:model"][0]
check("still patched after upsert", row.context_window == 131072)
check("flag still patched", row.supports_tools is True)

print("\nmerge, not replace")
store.set_override("test:model", cost_per_call=0.01)
patch = store.override_patches()["test:model"]
check("new field added", patch["cost_per_call"] == 0.01)
check("earlier field kept", patch["context_window"] == 131072)

print("\na patch may pre-date its model")
store.set_override("test:future", context_window=32768)
store.upsert_engine("test:future", adapter="fake", context_window=4096)
row = [r for r in store.engines() if r.engine_id == "test:future"][0]
check("applies the day the model lands", row.context_window == 32768)

print("\nthe router sees patched metadata")
# 8k of context needs headroom past test:small's real 2k window; the
# override is the only reason it becomes eligible.
store.upsert_engine("test:small", adapter="fake", context_window=2048,
                    cost_per_call=0.0)
router = Router(store)
d = router.route(TaskSpec(task_type="general", complexity=0.5,
                          context_tokens=8000))
check("unpatched small engine excluded",
      any(e["engine_id"] == "test:small" for e in d.breakdown["excluded"]))
store.set_override("test:small", context_window=65536)
d = router.route(TaskSpec(task_type="general", complexity=0.5,
                          context_tokens=8000))
check("patched small engine eligible",
      all(e["engine_id"] != "test:small" for e in d.breakdown["excluded"]))

print("\napplication is logged, once per instance")
fresh = RoutingStore(tmp)
before = sum("test:model" in m for m in records)
fresh.engines()
first = sum("test:model" in m for m in records) - before
fresh.engines()
second = sum("test:model" in m for m in records) - before
check("logged on first read", first == 1, f"saw {first}")
check("not repeated per read", second == first, f"saw {second}")

print("\nrefusals")
try:
    store.set_override("test:model", adapter="hijack")
    check("unknown field refused", False)
except ValueError as e:
    check("unknown field refused", "Not overridable" in str(e))
try:
    store.set_override("test:model")
    check("empty override refused", False)
except ValueError:
    check("empty override refused", True)
try:
    store.clear_override("test:never-patched")
    check("clearing a missing override is an error", False)
except KeyError:
    check("clearing a missing override is an error", True)

print("\nclearing restores discovered metadata")
store.clear_override("test:model")
row = [r for r in store.engines() if r.engine_id == "test:model"][0]
check("base values back", row.context_window == 8192
      and row.supports_tools is False)
check("overridable set stays honest",
      OVERRIDABLE == {"context_window", "max_output_tokens", "supports_tools",
                      "supports_thinking", "cost_in_per_mtok",
                      "cost_out_per_mtok", "cost_per_call"})

print("\nforge routing override and overrides")
import contextlib                                                  # noqa: E402
import io                                                          # noqa: E402

from forge.cli import main as forge_main                           # noqa: E402


def cli(argv):
    """The CLI in-process. argparse exits on an unknown command, and that
    must fail the case rather than end the script."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            code = forge_main(argv)
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    return code, out.getvalue()


code, out = cli(["routing", "override", "--engine", "test:model",
                 "--set", "context_window=65536", "--db", str(tmp)])
check("cli saves an override", code == 0
      and RoutingStore(tmp).override_patches().get("test:model", {})
      .get("context_window") == 65536, out[:80])
code, out = cli(["routing", "overrides", "--db", str(tmp)])
check("cli lists overrides", code == 0 and "test:model" in out
      and "context_window=65536" in out, out[:80])
code, out = cli(["routing", "override", "--engine", "test:model", "--clear",
                 "--db", str(tmp)])
check("cli clears it", code == 0
      and "test:model" not in RoutingStore(tmp).override_patches(), out[:80])

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
