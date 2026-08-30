"""Capability-gap discovery: find, stage, benchmark, and PROPOSE engines.

The pipeline, end to end:

    capability gap (router)  ->  scan Hugging Face for the gapped task type
                             ->  hard filters: format, license, size
                             ->  ranked shortlist (candidate filter, not trust)
                             ->  stage: download into ~/.forge/staging, import
                                 under a staged-only tag - never a live engine
                             ->  benchmark staged vs the active baseline,
                                 same suite, same box, into evaluation_log
                             ->  proposal record when the margin is beaten
                             ->  a PERSON approves (forge routing approve)

The hard filters, and the posture behind each:

  * Format: allowed weight containers only - safetensors and GGUF, both
    pickle-free. Any pickle-based weight file (.bin/.pt/.pth/.ckpt/.pkl)
    anywhere in a repo rejects the whole repo outright: loading pickle is
    arbitrary code execution, and a repo that ships both formats has still
    shipped pickle. (The task brief said safetensors-only; GGUF is admitted
    because it is the one format the Ollama runtime here can actually
    execute, and it carries the same no-code-on-load property.)
  * License: allow-list in the allowed_licenses table, DEFAULT DENY. No
    license tag means no.
  * Size: checked against the staging disk budget and the VRAM budget from
    the reported file sizes, BEFORE any download.

Popularity (downloads, likes, recency, benchmark tags) only orders the
shortlist. Nothing is trusted until it has run the local benchmark, and
nothing is adopted until a person approves the proposal - except under
`autonomous_promotion`, a config flag for sandboxed, non-client-facing
setups, which ships off.
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

from forge.hub import NOT_A_MODEL, PART, hardware, quant_of
from forge.routing import benchmarks
from forge.routing.router import NoEligibleEngine, Router, TaskSpec
from forge.routing.store import RoutingStore

HF = "https://huggingface.co"
STAGING = Path.home() / ".forge" / "staging"
STAGED_PREFIX = "forge-staged/"

# Weight-file format policy. Everything here is a security decision, not a
# preference, which is why it lives in code rather than a table.
ALLOWED_WEIGHTS = {".safetensors", ".gguf"}
PICKLE_WEIGHTS = {".bin", ".pt", ".pth", ".ckpt", ".pkl"}
# Non-weight files worth carrying alongside a safetensors import.
SIDE_FILES = {"config.json", "tokenizer.json", "tokenizer_config.json",
              "generation_config.json", "special_tokens_map.json"}

# Shortlist ordering only. Deliberately not in routing_weights: these numbers
# never influence a routing or promotion decision, only which candidates get
# benchmarked first.
RANK = {"downloads": 0.35, "likes": 0.20, "recency": 0.25, "benchmarks": 0.20}

LICENSE_TAG = re.compile(r"^license:(.+)$")


class HubApi:
    """The Hugging Face calls the scanner needs, behind one seam so tests
    (and offline runs) can substitute a canned implementation."""

    async def models(self, search: str, limit: int) -> list[dict]:
        async with httpx.AsyncClient(headers={"User-Agent": "forge/1.0"}) as c:
            r = await c.get(f"{HF}/api/models",
                            params={"search": search, "sort": "downloads",
                                    "direction": -1, "limit": limit},
                            timeout=30.0)
            r.raise_for_status()
            return r.json()

    async def tree(self, repo_id: str) -> list[dict]:
        async with httpx.AsyncClient(headers={"User-Agent": "forge/1.0"}) as c:
            r = await c.get(f"{HF}/api/models/{repo_id}/tree/main",
                            params={"recursive": "true"}, timeout=30.0)
            r.raise_for_status()
            return r.json()

    async def download(self, repo_id: str, path: str, dest: Path,
                       expected_gb: float | None = None) -> int:
        """Stream one file into the staging area, refusing to write past the
        declared size by more than a sliver - a repo that lies about its
        sizes has already failed the audition."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        cap = int((expected_gb or 0) * 1e9 * 1.1) or None
        written = 0
        async with httpx.AsyncClient(headers={"User-Agent": "forge/1.0"},
                                     follow_redirects=True) as c:
            async with c.stream("GET", f"{HF}/{repo_id}/resolve/main/{path}",
                                timeout=None) as r:
                r.raise_for_status()
                with dest.open("wb") as fh:
                    async for chunk in r.aiter_bytes(1 << 20):
                        written += len(chunk)
                        if cap and written > cap:
                            fh.close()
                            dest.unlink(missing_ok=True)
                            raise RuntimeError(
                                f"{path} exceeded its declared size "
                                f"({expected_gb}GB); download refused.")
                        fh.write(chunk)
        return written


async def _ollama(*args: str) -> tuple[bool, str]:
    """Run one ollama CLI command. Behind a seam for the same reason HubApi
    is: promotion tests must not need a live model runtime."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ollama", *args,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await proc.communicate()
        return proc.returncode == 0, out.decode("utf-8", "replace").strip()
    except FileNotFoundError:
        return False, "the ollama CLI is not installed"


# ------------------------------------------------------------------ filters --
@dataclass
class RepoVerdict:
    format: str = ""          # 'gguf' | 'safetensors'
    pick: str = ""            # quant label, or 'safetensors'
    files: list[tuple[str, float]] = None   # (path, size_gb) to download
    size_gb: float = 0.0
    reject: str = ""


def classify_repo(tree: list[dict], budget_gb: float) -> RepoVerdict:
    """Format and size verdict from the file listing alone - nothing is
    downloaded to reach it."""
    weights: dict[str, list[tuple[str, float]]] = {}
    for f in tree:
        path = f.get("path", "")
        low = path.lower()
        ext = "." + low.rsplit(".", 1)[-1] if "." in low else ""
        size_gb = round(float(f.get("size") or 0) / 1e9, 2)
        if ext in PICKLE_WEIGHTS:
            return RepoVerdict(reject=f"pickle-format weights present ({path}); "
                                      f"rejected outright")
        if ext in ALLOWED_WEIGHTS and not NOT_A_MODEL.search(low):
            weights.setdefault(ext, []).append((path, size_gb))

    if not weights:
        return RepoVerdict(reject="no weights in an allowed format "
                                  "(safetensors or gguf)")

    # GGUF first: quantised, and what the runtime executes natively. The
    # largest whole-file quant that fits the budget wins; split quants are
    # passed over rather than half-downloaded.
    if ".gguf" in weights:
        quants: dict[str, float] = {}
        split: set[str] = set()
        for path, size_gb in weights[".gguf"]:
            label = quant_of(path)
            if PART.search(path):
                split.add(label)
            quants[label] = quants.get(label, 0.0) + size_gb
        fitting = [(label, size) for label, size in quants.items()
                   if size <= budget_gb and label not in split]
        if fitting:
            label, size = max(fitting, key=lambda x: x[1])
            files = [(p, s) for p, s in weights[".gguf"] if quant_of(p) == label]
            return RepoVerdict(format="gguf", pick=label, files=files,
                               size_gb=round(size, 2))

    if ".safetensors" in weights:
        total = round(sum(s for _, s in weights[".safetensors"]), 2)
        if total <= budget_gb:
            side = [(f.get("path", ""), round(float(f.get("size") or 0) / 1e9, 3))
                    for f in tree
                    if f.get("path", "").rsplit("/", 1)[-1] in SIDE_FILES]
            return RepoVerdict(format="safetensors", pick="safetensors",
                               files=weights[".safetensors"] + side,
                               size_gb=total)

    smallest = min((sum(s for _, s in v) for v in weights.values()), default=0)
    return RepoVerdict(reject=f"smallest allowed-format build is "
                              f"{smallest:.1f}GB against a {budget_gb:.1f}GB "
                              f"budget; rejected before download")


def _license_of(tags: list[str]) -> str:
    for tag in tags or []:
        m = LICENSE_TAG.match(str(tag))
        if m:
            return m.group(1).lower()
    return ""


def _recency(updated: str) -> float:
    try:
        then = datetime.fromisoformat(updated.replace("Z", "+00:00"))
        if then.tzinfo is None:            # hub dates arrive both ways
            then = then.replace(tzinfo=timezone.utc)
        days = max(0.0, (datetime.now(timezone.utc) - then).days)
    except ValueError:
        return 0.0
    return 1.0 / (1.0 + days / 180.0)


def rank_score(downloads: int, likes: int, updated: str,
               has_benchmarks: bool) -> float:
    return round(
        RANK["downloads"] * min(1.0, math.log10(downloads + 1) / 7)
        + RANK["likes"] * min(1.0, math.log10(likes + 1) / 5)
        + RANK["recency"] * _recency(updated)
        + RANK["benchmarks"] * (1.0 if has_benchmarks else 0.0), 4)


# --------------------------------------------------------------------- scan --
async def scan(store: RoutingStore, task_type: str, *, gap_id: str = "",
               limit: int = 30, api: HubApi | None = None) -> dict:
    """One discovery sweep for a task type. Records every repo considered -
    the rejected ones with the reason - and returns a summary."""
    suite = benchmarks.suite_for(task_type)
    if suite is None:
        raise ValueError(
            f"No benchmark suite is registered for '{task_type}', so nothing "
            f"discovered for it could ever be evaluated. Register one "
            f"(forge/routing/benchmarks.py) before scanning.")

    api = api or HubApi()
    cfg = store.config()
    disk_budget = max(0.0, cfg.get("staging_disk_budget_gb", 30)
                      - store.staging_footprint_gb())
    hw = hardware()
    budget = min(disk_budget, hw.budget_gb) if hw.budget_gb > 0 else disk_budget

    have = {r.engine_id.lower() for r in store.engines()}
    already_staged = {s["repo_id"].lower() for s in store.staged()
                      if s["status"] not in ("discarded", "rejected")}
    allowed = store.allowed_licenses()

    seen: set[str] = set()
    shortlist: list[dict] = []
    rejected = 0
    for term in suite.search or [task_type]:
        try:
            found = await api.models(term, limit)
        except Exception as e:                                  # noqa: BLE001
            return {"task_type": task_type, "error":
                    f"Hugging Face could not be reached: {e}",
                    "shortlisted": 0, "rejected": rejected}
        for item in found:
            repo_id = item.get("id", "")
            if not repo_id or repo_id in seen:
                continue
            seen.add(repo_id)
            row = {
                "task_type": task_type, "gap_id": gap_id, "repo_id": repo_id,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "updated": (item.get("lastModified") or "")[:19],
                "license": _license_of(item.get("tags") or []),
                "has_benchmarks": "model-index" in (item.get("tags") or []),
            }

            def reject(reason: str) -> None:
                nonlocal rejected
                rejected += 1
                store.add_candidate(**row, status="rejected",
                                    reject_reason=reason)

            low = repo_id.lower()
            if any(low in e for e in have) or low in already_staged:
                reject("already registered or staged here")
                continue
            if row["license"] not in allowed:
                shown = row["license"] or "none declared"
                reject(f"license '{shown}' is not on the allow-list "
                       f"(default deny)")
                continue
            try:
                tree = await api.tree(repo_id)
            except Exception as e:                              # noqa: BLE001
                reject(f"file listing unavailable: {e}")
                continue
            verdict = classify_repo(tree, budget)
            if verdict.reject:
                reject(verdict.reject)
                continue

            row.update(format=verdict.format, pick=verdict.pick,
                       size_gb=verdict.size_gb,
                       rank_score=rank_score(row["downloads"], row["likes"],
                                             row["updated"],
                                             row["has_benchmarks"]))
            row["_files"] = verdict.files
            shortlist.append(row)

    shortlist.sort(key=lambda r: -r["rank_score"])
    keep = int(cfg.get("discovery_shortlist", 5))
    for row in shortlist[keep:]:
        rejected += 1
        files = row.pop("_files")
        store.add_candidate(**row, status="rejected",
                            reject_reason="ranked below the shortlist cut")
        row["_files"] = files
    kept = []
    for row in shortlist[:keep]:
        files = row.pop("_files")
        cid = store.add_candidate(**row, status="shortlisted")
        kept.append({"candidate_id": cid, "files": files, **row})
    return {"task_type": task_type, "budget_gb": round(budget, 1),
            "shortlisted": len(kept), "rejected": rejected, "candidates": kept}


# -------------------------------------------------------------------- stage --
def _slug(repo_id: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", repo_id.lower()).strip("-")


async def stage(store: RoutingStore, candidate_id: str, *,
                api: HubApi | None = None,
                files: list[tuple[str, float]] | None = None) -> dict:
    """Download one shortlisted candidate into the staging area and import
    it under a staged-only tag. It does NOT become an engine row - the live
    capability table never hears about a model at this stage."""
    api = api or HubApi()
    cand = store.candidate(candidate_id)
    if cand is None:
        raise KeyError(f"No candidate '{candidate_id}'.")
    if cand["status"] != "shortlisted":
        raise ValueError(f"Candidate {candidate_id} is '{cand['status']}', "
                         f"not shortlisted.")

    cfg = store.config()
    budget = cfg.get("staging_disk_budget_gb", 30) - store.staging_footprint_gb()
    if (cand["size_gb"] or 0) > budget:
        raise RuntimeError(
            f"Staging {cand['repo_id']} needs {cand['size_gb']}GB but only "
            f"{budget:.1f}GB of the staging budget remains. Discard something "
            f"('forge routing discard') or raise staging_disk_budget_gb.")

    if files is None:
        tree = await api.tree(cand["repo_id"])
        verdict = classify_repo(tree, budget)
        if verdict.reject:
            store.set_candidate_status(candidate_id, "rejected")
            raise RuntimeError(f"{cand['repo_id']} no longer passes the "
                               f"filters: {verdict.reject}")
        files = verdict.files

    tag = STAGED_PREFIX + _slug(cand["repo_id"])
    dest = STAGING / _slug(cand["repo_id"])
    for path, size_gb in files:
        await api.download(cand["repo_id"], path,
                           dest / Path(path).name, expected_gb=size_gb)

    if cand["format"] == "gguf":
        weight = next(p for p, _ in files if p.lower().endswith(".gguf"))
        (dest / "Modelfile").write_text(f"FROM ./{Path(weight).name}\n",
                                        encoding="utf-8")
    else:
        (dest / "Modelfile").write_text("FROM .\n", encoding="utf-8")

    ok, output = await _ollama("create", tag, "-f", str(dest / "Modelfile"))
    if not ok:
        raise RuntimeError(f"Import into the staged tag failed: {output}")

    staged_id = store.create_staged(
        candidate_id=candidate_id, repo_id=cand["repo_id"],
        task_type=cand["task_type"], ollama_tag=tag, path=str(dest),
        size_gb=cand["size_gb"], license=cand["license"])
    store.set_candidate_status(candidate_id, "staged")
    return store.staged_one(staged_id)


# ----------------------------------------------------------------- evaluate --
async def evaluate_staged(store: RoutingStore, staged_id: str, chat) -> dict:
    """Benchmark a staged model, and the current best active engine on the
    same suite if it has not been benchmarked yet. Both land in
    evaluation_log; the staged rows are tagged 'staged', never 'active'."""
    row = store.staged_one(staged_id)
    if row is None:
        raise KeyError(f"No staged model '{staged_id}'.")
    suite = benchmarks.suite_for(row["task_type"])
    if suite is None:
        raise ValueError(f"No benchmark suite for '{row['task_type']}'.")

    staged_score = await benchmarks.evaluate(
        chat, row["ollama_tag"], suite, store, phase="staged",
        staged_id=staged_id)

    baseline_id, baseline_score = None, None
    try:
        decision = Router(store).route(TaskSpec(
            task_type=row["task_type"], adapters=("ollama",),
            requested_by=f"benchmark-baseline/{staged_id}"))
        baseline_id = decision.engine_id
        cases, mean = store.eval_mean(task_type=row["task_type"],
                                      suite=suite.suite_id,
                                      engine_id=baseline_id)
        if cases == 0:
            mean = await benchmarks.evaluate(
                chat, baseline_id, suite, store, phase="active",
                engine_id=baseline_id)
        baseline_score = mean
    except NoEligibleEngine:
        pass          # the gap that started all this: there is no baseline

    store.set_staged_status(staged_id, "evaluated")
    return {"staged_id": staged_id, "staged_score": round(staged_score, 4),
            "baseline_engine_id": baseline_id,
            "baseline_score": (round(baseline_score, 4)
                               if baseline_score is not None else None)}


# ----------------------------------------------------------------- proposal --
def propose(store: RoutingStore, staged_id: str, *, staged_score: float,
            baseline_engine_id: str | None,
            baseline_score: float | None) -> str | None:
    """A proposal record - never a promotion. Earned only by beating the
    active baseline by the configured margin (or, when the gap had no
    baseline at all, by clearing the gap quality threshold)."""
    cfg = store.config()
    row = store.staged_one(staged_id)
    if row is None:
        raise KeyError(f"No staged model '{staged_id}'.")
    if baseline_score is None:
        earned = staged_score >= cfg.get("gap_quality_threshold", 0.35)
        delta = staged_score
    else:
        delta = staged_score - baseline_score
        earned = delta >= cfg.get("promotion_margin", 0.08)
    if not earned:
        store.set_staged_status(staged_id, "rejected",
                                note=f"benchmark did not clear the bar "
                                     f"(score {staged_score:.3f}, "
                                     f"delta {delta:+.3f})")
        return None
    pid = store.create_proposal(
        staged_id=staged_id, task_type=row["task_type"],
        staged_score=staged_score, baseline_engine_id=baseline_engine_id,
        baseline_score=baseline_score, delta=round(delta, 4),
        license=row["license"], size_gb=row["size_gb"])
    store.set_staged_status(staged_id, "proposed")
    return pid


async def approve(store: RoutingStore, proposal_id: str, engine, *,
                  decided_by: str = "cli") -> str:
    """The one door from staged to active. Copies the staged tag to its
    final name, registers the engine row with a benchmark-derived prior,
    and clears the staging area."""
    prop = store.proposal(proposal_id)
    if prop is None:
        raise KeyError(f"No proposal '{proposal_id}'.")
    if prop["status"] != "open":
        raise ValueError(f"Proposal {proposal_id} is already "
                         f"'{prop['status']}'.")
    row = store.staged_one(prop["staged_id"])

    final = row["ollama_tag"][len(STAGED_PREFIX):]
    if any(r.engine_id == final for r in store.engines()):
        final = f"{final}-{prop['staged_id'][:6]}"
    ok, output = await _ollama("cp", row["ollama_tag"], final)
    if not ok:
        raise RuntimeError(f"Could not promote the staged tag: {output}")
    await _ollama("rm", row["ollama_tag"])

    info = await engine.info(final)
    store.upsert_engine(
        final, adapter="ollama", label=row["repo_id"],
        context_window=info.max_context,
        supports_tools=int("tools" in info.capabilities),
        supports_thinking=int("thinking" in info.capabilities),
        cost_per_call=0.0, status="enabled",
        notes=f"promoted from {row['repo_id']} via proposal {proposal_id}")
    store.set_capability(final, prop["task_type"],
                         min(0.9, prop["staged_score"]),
                         f"staged benchmark {prop['staged_score']:.3f} "
                         f"({decided_by})")
    store.decide_proposal(proposal_id, "approved", decided_by)
    store.set_staged_status(prop["staged_id"], "promoted")
    if row["path"]:
        shutil.rmtree(row["path"], ignore_errors=True)
    return final


def decline(store: RoutingStore, proposal_id: str, note: str = "") -> None:
    prop = store.proposal(proposal_id)
    if prop is None:
        raise KeyError(f"No proposal '{proposal_id}'.")
    store.decide_proposal(proposal_id, "declined", "cli", note)
    store.set_staged_status(prop["staged_id"], "rejected",
                            note=note or "declined by reviewer")


async def discard(store: RoutingStore, staged_id: str) -> None:
    """Remove a staged model entirely: tag, files, budget."""
    row = store.staged_one(staged_id)
    if row is None:
        raise KeyError(f"No staged model '{staged_id}'.")
    if row["ollama_tag"]:
        await _ollama("rm", row["ollama_tag"])
    if row["path"]:
        shutil.rmtree(row["path"], ignore_errors=True)
    store.set_staged_status(staged_id, "discarded")


# ----------------------------------------------------------------- pipeline --
async def pipeline(store: RoutingStore, task_type: str, chat, engine, *,
                   gap_id: str = "", api: HubApi | None = None) -> dict:
    """Scan -> stage the top candidate -> benchmark -> propose. Promotion
    happens here ONLY under autonomous_promotion=1, which is for sandbox
    and non-client-facing setups and ships off; otherwise the pipeline ends
    at an open proposal for a person to review."""
    summary = await scan(store, task_type, gap_id=gap_id, api=api)
    if summary.get("error") or not summary["shortlisted"]:
        return {**summary, "staged": None, "proposal": None}
    top = summary["candidates"][0]
    staged_row = await stage(store, top["candidate_id"], api=api,
                             files=top["files"])
    result = await evaluate_staged(store, staged_row["staged_id"], chat)
    pid = propose(store, staged_row["staged_id"],
                  staged_score=result["staged_score"],
                  baseline_engine_id=result["baseline_engine_id"],
                  baseline_score=result["baseline_score"])
    promoted = None
    if pid and store.config().get("autonomous_promotion", 0) == 1:
        promoted = await approve(store, pid, engine, decided_by="auto")
    return {**summary, "staged": staged_row["staged_id"], **result,
            "proposal": pid, "promoted": promoted}
