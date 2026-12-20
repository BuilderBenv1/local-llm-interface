"""The capability-gap discovery pipeline, offline, end to end.

Network and model runtime are faked at the seams built for it (HubApi, the
_ollama wrapper, the chat callable), so what is pinned here is the policy:
pickle rejected outright, license default-deny, size checked before any
download, popularity ordering only, proposal-not-adoption, and the
autonomous flag shipping off.
"""
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.routing import (NoEligibleEngine, Router, RoutingStore,  # noqa: E402
                           TaskSpec)
from forge.routing import benchmarks, discovery  # noqa: E402

fails = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{'' if ok else '  ' + str(detail)[:160]}")
    if not ok:
        fails.append(label)


run = asyncio.run
tmp = Path(tempfile.mkdtemp())
store = RoutingStore(tmp / "d.db")
router = Router(store)

# ---------------------------------------------------------------- fakes -----
GOOD = {"factual": "Au", "instruction": "red\nblue\nyellow"}
BAD = {"factual": "gold is shiny", "instruction": "I like colours"}


class FakeCompletion:
    def __init__(self, text):
        self.text = text


def make_chat(answers_by_model):
    async def chat(model, messages, **kw):
        prompt = messages[-1]["content"]
        answers = answers_by_model.get(model, {})
        for case in benchmarks.suite_for("general").cases:
            if case.prompt == prompt:
                return FakeCompletion(answers.get(case.id, "no idea"))
        return FakeCompletion("no idea")
    return chat


class FakeApi:
    def __init__(self, models, trees):
        self._models, self._trees = models, trees
        self.tree_calls, self.download_calls = [], []

    async def models(self, search, limit):
        return self._models

    async def tree(self, repo_id):
        self.tree_calls.append(repo_id)
        return self._trees.get(repo_id, [])

    async def download(self, repo_id, path, dest, expected_gb=None):
        self.download_calls.append((repo_id, path))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake weights")
        return 12


OLLAMA_CALLS = []


async def fake_ollama(*args):
    OLLAMA_CALLS.append(args)
    return True, ""


discovery._ollama = fake_ollama


class FakeModelInfo:
    max_context = 32768
    capabilities = {"tools"}


class FakeEngine:
    async def info(self, name):
        return FakeModelInfo()


# ------------------------------------------------------- gap logging --------
print("capability gaps from the router")
try:
    router.route(TaskSpec(task_type="general"))
    check("empty table still raises", False)
except NoEligibleEngine as e:
    check("empty table still raises", True)
    check("error points at discovery", "routing discover" in str(e))
check("gap recorded", len(store.gaps()) == 1
      and store.gaps()[0]["reason"] == "no_eligible_engine")
try:
    router.route(TaskSpec(task_type="general"))
except NoEligibleEngine:
    pass
check("gap deduplicated inside the window", len(store.gaps()) == 1)

store.upsert_engine("weak:1b", adapter="ollama", context_window=32768)
store.set_capability("weak:1b", "general", 0.0, "fixture: known bad")
decision = router.route(TaskSpec(task_type="general"))
check("below-threshold still routes", decision.engine_id == "weak:1b")
check("below-threshold gap recorded",
      any(g["reason"] == "below_threshold" for g in store.gaps()))
check("gapped task types awaiting a scan",
      store.unscanned_gap_task_types() == ["general"])

# ------------------------------------------------------ format policy -------
print("\nformat policy")
v = discovery.classify_repo(
    [{"path": "model.safetensors", "size": 2e9},
     {"path": "pytorch_model.bin", "size": 2e9}], budget_gb=30)
check("pickle alongside safetensors rejects the whole repo",
      "pickle" in v.reject and "rejected outright" in v.reject)
v = discovery.classify_repo([{"path": "weights/model.pt", "size": 1e9}], 30)
check("pickle-only repo rejected", "pickle" in v.reject)
v = discovery.classify_repo([{"path": "model.h5", "size": 1e9}], 30)
check("unknown format rejected (default deny)", "allowed format" in v.reject)
v = discovery.classify_repo(
    [{"path": "m-Q4_K_M.gguf", "size": 5e9},
     {"path": "m-Q8_0.gguf", "size": 9e9},
     {"path": "m-F16.gguf", "size": 60e9},
     {"path": "m-mmproj.gguf", "size": 0.5e9}], budget_gb=10)
check("largest fitting gguf quant picked", v.format == "gguf"
      and v.pick == "Q8_0" and v.size_gb == 9.0, v)
v = discovery.classify_repo(
    [{"path": "model-00001-of-00002.safetensors", "size": 3e9},
     {"path": "model-00002-of-00002.safetensors", "size": 3e9},
     {"path": "config.json", "size": 1e3}], budget_gb=10)
check("safetensors shards summed, side files carried",
      v.format == "safetensors" and v.size_gb == 6.0
      and any(p == "config.json" for p, _ in v.files))
v = discovery.classify_repo(
    [{"path": "model.safetensors", "size": 50e9}], budget_gb=10)
check("oversize rejected BEFORE download", "before download" in v.reject)

# ------------------------------------------------------------- scanning -----
print("\nscan filters and ranking")
MODELS = [
    {"id": "good/model-a", "downloads": 500000, "likes": 900,
     "lastModified": "2026-08-01T00:00:00Z",
     "tags": ["license:mit", "model-index"]},
    {"id": "good/model-b", "downloads": 1000, "likes": 3,
     "lastModified": "2024-01-01T00:00:00Z", "tags": ["license:apache-2.0"]},
    {"id": "shady/pickled", "downloads": 9e6, "likes": 5000,
     "lastModified": "2026-08-01T00:00:00Z", "tags": ["license:mit"]},
    {"id": "closed/model", "downloads": 8e6, "likes": 4000,
     "lastModified": "2026-08-01T00:00:00Z", "tags": ["license:research-only"]},
    {"id": "mystery/model", "downloads": 7e6, "likes": 3000,
     "lastModified": "2026-08-01T00:00:00Z", "tags": []},
    {"id": "huge/model", "downloads": 6e6, "likes": 2000,
     "lastModified": "2026-08-01T00:00:00Z", "tags": ["license:mit"]},
]
TREES = {
    "good/model-a": [{"path": "m-Q4_K_M.gguf", "size": 4e9}],
    "good/model-b": [{"path": "m-Q4_K_M.gguf", "size": 4e9}],
    "shady/pickled": [{"path": "m.gguf", "size": 4e9},
                      {"path": "rng_state.pkl", "size": 1e3}],
    "huge/model": [{"path": "m-F16.gguf", "size": 500e9}],
}
api = FakeApi(MODELS, TREES)
summary = run(discovery.scan(store, "general", api=api))
by_repo = {c["repo_id"]: c for c in store.candidates(task_type="general", limit=99)}
check("clean repos shortlisted", summary["shortlisted"] == 2)
check("popular repo ranked first",
      summary["candidates"][0]["repo_id"] == "good/model-a")
check("pickle repo rejected in scan",
      "pickle" in by_repo["shady/pickled"]["reject_reason"])
check("license default-deny in scan",
      "allow-list" in by_repo["closed/model"]["reject_reason"])
check("missing license rejected",
      "none declared" in by_repo["mystery/model"]["reject_reason"])
check("oversize rejected without download",
      "before download" in by_repo["huge/model"]["reject_reason"]
      and not api.download_calls)
check("license checked before any tree fetch",
      "closed/model" not in api.tree_calls
      and "mystery/model" not in api.tree_calls)
check("scan satisfies the gap",
      store.unscanned_gap_task_types() == [])
try:
    store.add_task_type("image_gen", "no suite yet")
    run(discovery.scan(store, "image_gen", api=api))
    check("scan without a benchmark suite refuses loudly", False)
except ValueError as e:
    check("scan without a benchmark suite refuses loudly",
          "benchmark suite" in str(e))

# ------------------------------------------------- staging + benchmark ------
print("\nstaging and evaluation")
top = summary["candidates"][0]
staged_row = run(discovery.stage(store, top["candidate_id"], api=api,
                                 files=top["files"]))
check("staged under the staged-only prefix",
      staged_row["ollama_tag"] == "forge-staged/good-model-a")
check("weights landed in the staging area, not the model dir",
      api.download_calls == [("good/model-a", "m-Q4_K_M.gguf")]
      and discovery.STAGING in Path(staged_row["path"]).parents)
check("no engine row was created by staging",
      all(r.engine_id != "forge-staged/good-model-a" for r in store.engines()))
check("candidate marked staged",
      store.candidate(top["candidate_id"])["status"] == "staged")

chat = make_chat({"forge-staged/good-model-a": GOOD, "weak:1b": BAD})
result = run(discovery.evaluate_staged(store, staged_row["staged_id"], chat))
check("staged model aced its suite", result["staged_score"] == 1.0)
check("baseline evaluated on the same suite",
      result["baseline_engine_id"] == "weak:1b"
      and result["baseline_score"] < 0.5)
rows = store._db.execute(
    "SELECT phase, COUNT(*) FROM evaluation_log GROUP BY phase").fetchall()
phases = {r[0]: r[1] for r in rows}
check("eval log rows tagged staged vs active",
      phases.get("staged", 0) == 2 and phases.get("active", 0) == 2, phases)

# --------------------------------------------------- proposal, approval -----
print("\nproposal, not auto-adoption")
check("autonomous promotion ships OFF",
      store.config().get("autonomous_promotion") == 0)
pid = discovery.propose(store, staged_row["staged_id"],
                        staged_score=result["staged_score"],
                        baseline_engine_id=result["baseline_engine_id"],
                        baseline_score=result["baseline_score"])
check("winning margin earns an open proposal",
      pid is not None and store.proposal(pid)["status"] == "open")
check("proposal records the evidence",
      store.proposal(pid)["delta"] > 0.4
      and store.proposal(pid)["license"] == "mit")
check("nothing promoted yet",
      all(r.engine_id != "good-model-a" for r in store.engines()))

final = run(discovery.approve(store, pid, FakeEngine()))
check("approval promotes to an active engine",
      final == "good-model-a"
      and any(r.engine_id == final and r.status == "enabled"
              for r in store.engines()))
check("benchmark score seeds the capability prior",
      store.prior(final, "general") == 0.9)
check("proposal closed with the decider",
      store.proposal(pid)["status"] == "approved"
      and store.proposal(pid)["decided_by"] == "cli")
check("staged tag renamed away",
      ("cp", "forge-staged/good-model-a", "good-model-a") in OLLAMA_CALLS
      and ("rm", "forge-staged/good-model-a") in OLLAMA_CALLS)
check("staged row marked promoted",
      store.staged_one(staged_row["staged_id"])["status"] == "promoted")
try:
    run(discovery.approve(store, pid, FakeEngine()))
    check("double approval refused", False)
except ValueError:
    check("double approval refused", True)

# losing margin -> rejected, no proposal
staged2 = run(discovery.stage(store,
                              summary["candidates"][1]["candidate_id"],
                              api=api, files=summary["candidates"][1]["files"]))
none = discovery.propose(store, staged2["staged_id"], staged_score=0.4,
                         baseline_engine_id="weak:1b", baseline_score=0.38)
check("thin margin earns nothing", none is None
      and store.staged_one(staged2["staged_id"])["status"] == "rejected")
run(discovery.discard(store, staged2["staged_id"]))
check("discard frees tag and disk",
      store.staged_one(staged2["staged_id"])["status"] == "discarded"
      and ("rm", staged2["ollama_tag"]) in OLLAMA_CALLS
      and not Path(staged2["path"]).exists())

print("\nautonomous flag (sandbox contexts)")
store._db.execute("UPDATE routing_config SET value = 1 "
                  "WHERE name = 'autonomous_promotion'")
store._db.commit()
api2 = FakeApi([{"id": "auto/model-c", "downloads": 1000, "likes": 10,
                 "lastModified": "2026-08-01T00:00:00Z",
                 "tags": ["license:mit"]}],
               {"auto/model-c": [{"path": "c-Q4_K_M.gguf", "size": 2e9}]})
chat2 = make_chat({"forge-staged/auto-model-c": GOOD})
out = run(discovery.pipeline(store, "general", chat2, FakeEngine(), api=api2))
check("autonomous pipeline promotes without a human",
      out["promoted"] == "auto-model-c"
      and store.proposal(out["proposal"])["decided_by"] == "auto")

print("\nOK" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
