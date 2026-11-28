"""The library: reusable agents, workflow templates, presets, and usage.

This is what makes Forge repeatable rather than a one-off runner. An agent you
write once is available to every workflow. A workflow you run often can be
saved with its inputs as a preset. Anything you build can become a template.

Everything is a plain file you can read, edit, diff and copy between machines.
Agents and templates live in the project; presets and usage counts live in
~/.forge because they are personal rather than part of the project.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from forge.agents import AgentDef, builtin_agents
from forge.harness.graph import WorkflowError, _mini_yaml

HOME = Path.home() / ".forge"
AGENTS_DIR = Path("agents")
TEMPLATES_DIR = Path("templates")
PRESETS_FILE = HOME / "presets.json"
USAGE_FILE = HOME / "usage.json"

# How many runs before Forge suggests turning the inputs into a preset.
SUGGEST_AFTER = 3


@dataclass
class Preset:
    id: str
    workflow: str
    name: str
    inputs: dict[str, str] = field(default_factory=dict)
    model: str = ""
    created: float = field(default_factory=time.time)
    uses: int = 0


@dataclass
class Template:
    id: str
    name: str
    description: str
    category: str
    source: str
    nodes: int = 0


def _read_yaml(path: Path) -> dict:
    data = _mini_yaml(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise WorkflowError(f"{path.name} is not a mapping.")
    return data


# --------------------------------------------------------------- agents ----
def load_agents() -> tuple[dict[str, AgentDef], list[str]]:
    """Built-in agents, plus anything in ./agents. A file may override a
    built-in by using the same name, so you can retune 'builder' for your own
    stack without editing the package."""
    agents = builtin_agents()
    problems: list[str] = []
    if not AGENTS_DIR.exists():
        return agents, problems
    for path in sorted(AGENTS_DIR.glob("*.yaml")):
        try:
            data = _read_yaml(path)
            name = str(data.get("name") or path.stem).strip()
            if not name:
                raise WorkflowError("missing 'name'")
            prompt = str(data.get("prompt") or "").strip()
            if not prompt:
                raise WorkflowError("missing 'prompt'")
            agents[name] = AgentDef(
                name=name,
                prompt=prompt,
                model=str(data.get("model") or ""),
                temperature=float(data.get("temperature", 0.3)),
                description=str(data.get("description") or ""),
                default_tools=list(data.get("tools") or []),
                skills=list(data.get("skills") or []),
                task_type=str(data.get("task_type") or ""),
                effort=str(data.get("effort") or ""),
            )
        except Exception as e:                                  # noqa: BLE001
            problems.append(f"{path.name}: {e}")
    return agents, problems


def save_agent(name: str, data: dict) -> Path:
    AGENTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c for c in name if c.isalnum() or c in "-_") or "agent"
    path = AGENTS_DIR / f"{safe}.yaml"
    tools = data.get("tools") or []
    lines = [
        f"name: {safe}",
        f"description: {data.get('description', '').strip()}",
        f"temperature: {float(data.get('temperature', 0.3))}",
    ]
    if data.get("model"):
        lines.append(f"model: {data['model']}")
    if data.get("task_type"):
        lines.append(f"task_type: {data['task_type']}")
    if data.get("effort"):
        lines.append(f"effort: {data['effort']}")
    if tools:
        lines.append("tools: [" + ", ".join(tools) + "]")
    if data.get("skills"):
        lines.append("skills: [" + ", ".join(data["skills"]) + "]")
    lines += ["prompt: |"]
    lines += [f"  {ln}" for ln in str(data.get("prompt", "")).strip().splitlines()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------ templates ----
def load_templates() -> list[Template]:
    out: list[Template] = []
    if not TEMPLATES_DIR.exists():
        return out
    for path in sorted(TEMPLATES_DIR.glob("*.yaml")):
        source = path.read_text(encoding="utf-8")
        try:
            data = _read_yaml(path)
            out.append(Template(
                id=path.stem,
                name=str(data.get("name") or path.stem),
                description=str(data.get("description") or ""),
                category=str(data.get("category") or "General"),
                source=source,
                nodes=len(data.get("nodes") or []),
            ))
        except Exception:
            continue
    return out


# -------------------------------------------------------------- presets ----
def _load_json(path: Path, fallback: Any) -> Any:
    if not path.exists():
        return fallback
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return fallback


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_presets(workflow: str | None = None) -> list[Preset]:
    raw = _load_json(PRESETS_FILE, [])
    presets = [Preset(**p) for p in raw if isinstance(p, dict)]
    if workflow:
        presets = [p for p in presets if p.workflow == workflow]
    return sorted(presets, key=lambda p: (-p.uses, p.name))


def save_preset(workflow: str, name: str, inputs: dict, model: str = "") -> Preset:
    presets = load_presets()
    pid = f"{workflow}:{name}".lower().replace(" ", "-")
    existing = next((p for p in presets if p.id == pid), None)
    if existing:
        existing.inputs, existing.model = inputs, model
        preset = existing
    else:
        preset = Preset(id=pid, workflow=workflow, name=name,
                        inputs=inputs, model=model)
        presets.append(preset)
    _save_json(PRESETS_FILE, [asdict(p) for p in presets])
    return preset


def delete_preset(pid: str) -> None:
    presets = [p for p in load_presets() if p.id != pid]
    _save_json(PRESETS_FILE, [asdict(p) for p in presets])


def touch_preset(pid: str) -> None:
    presets = load_presets()
    for p in presets:
        if p.id == pid:
            p.uses += 1
    _save_json(PRESETS_FILE, [asdict(p) for p in presets])


# ---------------------------------------------------------------- usage ----
def record_run(workflow: str, inputs: dict, model: str) -> None:
    """Remember what was run, so Forge can notice a habit forming."""
    usage = _load_json(USAGE_FILE, {})
    entry = usage.setdefault(workflow, {"count": 0, "last": 0.0, "recent": []})
    entry["count"] += 1
    entry["last"] = time.time()
    entry["recent"].insert(0, {"inputs": inputs, "model": model, "at": time.time()})
    entry["recent"] = entry["recent"][:12]
    _save_json(USAGE_FILE, usage)


def usage_for(workflow: str) -> dict:
    return _load_json(USAGE_FILE, {}).get(
        workflow, {"count": 0, "last": 0.0, "recent": []})


def all_usage() -> dict:
    return _load_json(USAGE_FILE, {})


def suggestion_for(workflow: str) -> dict | None:
    """"You run this a lot - want to save it?"

    Fires when a workflow has been run enough times with a repeated set of
    inputs and there is no preset covering it yet. Deliberately quiet: one
    suggestion, based on an exact repeat, not a guess.
    """
    entry = usage_for(workflow)
    if entry["count"] < SUGGEST_AFTER:
        return None
    recent = [r for r in entry.get("recent", []) if r.get("inputs")]
    if len(recent) < 2:
        return None

    counts: dict[str, int] = {}
    first_seen: dict[str, dict] = {}
    for run in recent:
        key = json.dumps(run["inputs"], sort_keys=True)
        counts[key] = counts.get(key, 0) + 1
        first_seen.setdefault(key, run)
    key, hits = max(counts.items(), key=lambda kv: kv[1])
    if hits < 2:
        return None

    inputs = first_seen[key]["inputs"]
    for existing in load_presets(workflow):
        if existing.inputs == inputs:
            return None
    return {"workflow": workflow, "inputs": inputs,
            "model": first_seen[key].get("model", ""),
            "times": hits, "total": entry["count"]}
