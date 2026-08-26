"""What this person actually works on, read from their own machine.

A model recommendation is only worth anything against a specific person's work,
so this builds a picture from two sources that are already here: the git repos
on disk, and the prompts in the Claude Code history. Nothing is fetched and
nothing is sent anywhere by this module - it only reads and summarises.

Prompts are quoted rather than paraphrased, and truncated hard. The profile is
meant to be short enough to read in full before deciding to hand it to anything.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

HOME = Path.home()
CLAUDE_PROJECTS = HOME / ".claude" / "projects"
CACHE = HOME / ".forge" / "profile.json"

# Where to look for repos. The Claude history names the directories that have
# actually been worked in, so it doubles as the search list.
EXTRA_ROOTS = [Path("C:/Projects"), HOME / "Documents", HOME / "Downloads"]

LANGUAGE = {
    ".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript/React",
    ".js": "JavaScript", ".jsx": "JavaScript/React", ".sol": "Solidity",
    ".rs": "Rust", ".go": "Go", ".java": "Java", ".rb": "Ruby",
    ".php": "PHP", ".cs": "C#", ".swift": "Swift", ".kt": "Kotlin",
    ".sql": "SQL", ".sh": "Shell", ".ps1": "PowerShell",
}

# Prompts that say nothing about what the person works on.
NOISE = re.compile(
    r"^(y|n|ok|okay|yes|no|go|do it|continue|carry on|thanks|ta|cheers|"
    r"proceed|next|stop|wait|hmm+|lol|\W*)$", re.I)

SKIP_PREFIX = ("<", "[Request interrupted", "Caveat:", "/", "#")


@dataclass
class Profile:
    built_at: float = 0.0
    projects: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    repos: list[dict] = field(default_factory=list)
    themes: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    sessions: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def as_text(self, prompt_sample: int = 26) -> str:
        """The form handed to whatever is doing the judging."""
        lines = ["## What this person builds", ""]
        if self.projects:
            lines += [f"Projects worked in recently: {', '.join(self.projects[:14])}", ""]
        if self.languages:
            lines += [f"Languages, most used first: {', '.join(self.languages[:10])}", ""]
        if self.repos:
            lines.append("Repositories:")
            for r in self.repos[:8]:
                lines.append(f"- {r['name']} ({r['commits']} commits) - {r['recent']}")
            lines.append("")
        if self.prompts:
            lines.append(f"A sample of what they ask for, in their own words "
                         f"(from {self.sessions} sessions):")
            for p in self.prompts[:prompt_sample]:
                lines.append(f"- {p}")
        return "\n".join(lines)


def _decode_project_dir(name: str) -> str:
    """C--Projects-storytotell-main -> storytotell-main"""
    parts = [p for p in name.split("-") if p and p not in ("C", "Users")]
    if parts and parts[0].lower() == "theka":
        parts = parts[1:]
    return "-".join(parts) or name


def _user_prompts(path: Path, cap: int = 6) -> list[str]:
    out: list[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if len(out) >= cap:
                    break
                if '"type":"user"' not in line and '"type": "user"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") != "user":
                    continue
                content = (event.get("message") or {}).get("content")
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    text = " ".join(
                        b.get("text", "") for b in content
                        if isinstance(b, dict) and b.get("type") == "text")
                else:
                    continue
                text = " ".join(text.split())
                if not text or text.startswith(SKIP_PREFIX) or NOISE.match(text):
                    continue
                if len(text) < 25:            # too short to carry any signal
                    continue
                out.append(text[:200])
    except OSError:
        return out
    return out


def _git_repos(roots: list[Path], limit: int = 12) -> list[dict]:
    found: list[dict] = []
    for root in roots:
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for d in children:
            if len(found) >= limit:
                return found
            if not (d / ".git").is_dir():
                continue
            entry = {"name": d.name, "path": str(d), "commits": 0, "recent": ""}
            try:
                count = subprocess.run(
                    ["git", "-C", str(d), "rev-list", "--count", "HEAD"],
                    capture_output=True, text=True, timeout=15)
                entry["commits"] = int((count.stdout or "0").strip() or 0)
                subjects = subprocess.run(
                    ["git", "-C", str(d), "log", "-6", "--format=%s"],
                    capture_output=True, text=True, timeout=15)
                lines = [s.strip() for s in (subjects.stdout or "").splitlines() if s.strip()]
                entry["recent"] = "; ".join(lines[:3])[:220]
            except Exception:                                   # noqa: BLE001
                pass
            found.append(entry)
    return found


def _languages(repos: list[dict], per_repo: int = 4000) -> list[str]:
    tally: Counter[str] = Counter()
    for r in repos:
        root = Path(r["path"])
        seen = 0
        for p in root.rglob("*"):
            if seen >= per_repo:
                break
            if not p.is_file():
                continue
            parts = p.parts
            if any(x in parts for x in
                   (".git", "node_modules", "venv", ".venv", "__pycache__",
                    "dist", "build", ".next", "site-packages")):
                continue
            seen += 1
            lang = LANGUAGE.get(p.suffix.lower())
            if lang:
                tally[lang] += 1
    return [lang for lang, _ in tally.most_common()]


def build(max_sessions: int = 90) -> Profile:
    """Read the machine and summarise it. Cheap enough to run on demand."""
    profile = Profile(built_at=time.time())

    projects: list[str] = []
    if CLAUDE_PROJECTS.is_dir():
        dirs = sorted(CLAUDE_PROJECTS.iterdir(),
                      key=lambda d: d.stat().st_mtime if d.exists() else 0,
                      reverse=True)
        for d in dirs:
            if d.is_dir():
                projects.append(_decode_project_dir(d.name))
    profile.projects = [p for p in dict.fromkeys(projects) if p][:20]

    # Newest sessions first, so the picture reflects current work rather than
    # whatever was being built a year ago.
    sessions = sorted(CLAUDE_PROJECTS.rglob("*.jsonl"),
                      key=lambda p: p.stat().st_mtime, reverse=True) \
        if CLAUDE_PROJECTS.is_dir() else []
    prompts: list[str] = []
    for path in sessions[:max_sessions]:
        prompts.extend(_user_prompts(path))
    profile.sessions = min(len(sessions), max_sessions)

    seen: set[str] = set()
    unique: list[str] = []
    for p in prompts:
        key = p.lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    profile.prompts = unique[:80]

    roots = list(EXTRA_ROOTS)
    profile.repos = _git_repos(roots)
    profile.languages = _languages(profile.repos)
    return profile


def save(profile: Profile) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")


def load(max_age_hours: float = 24.0) -> Profile | None:
    if not CACHE.exists():
        return None
    try:
        raw = json.loads(CACHE.read_text(encoding="utf-8"))
    except Exception:                                           # noqa: BLE001
        return None
    profile = Profile(**raw)
    if time.time() - profile.built_at > max_age_hours * 3600:
        return None
    return profile


def get(max_age_hours: float = 24.0) -> Profile:
    cached = load(max_age_hours)
    if cached is not None:
        return cached
    fresh = build()
    save(fresh)
    return fresh
