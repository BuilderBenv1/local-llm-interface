"""Agent Skills: packaged know-how a step can be handed.

A skill is a folder with a SKILL.md in it - YAML frontmatter carrying a `name`
and a `description`, then Markdown instructions - optionally alongside
reference files. It is the open format published at github.com/anthropics/skills,
so a skill written for Claude can be dropped into ./skills and used here, and
one written here works there.

Where Forge differs from a cloud harness is in who decides to load one. There,
the model reads a list of descriptions and chooses. Here a workflow node or an
agent names the skills it wants and Python puts the instructions in the prompt:
a small local model is not asked to make a routing decision it is bad at, and
a step's prompt stays exactly as large as its author declared.

Bundled files are the one part left to the model. They are listed in the
prompt and readable through `read_skill_file`, which is read-only and jailed
to the skill's own folder. Forge never executes anything a skill ships.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forge.tools.base import ToolContext, ToolResult, ToolSpec, safe_path

SKILLS_DIR = Path("skills")
HOME_SKILLS_DIR = Path.home() / ".forge" / "skills"

# Rough, and deliberately so: the point is to catch a 40-page skill being
# pointed at a 16k window, not to count tokens.
CHARS_PER_TOKEN = 4
MAX_LISTED_FILES = 40
MAX_FILE_CHARS = 24_000

_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_GITHUB_SOURCE = re.compile(
    r"^(?P<owner>[A-Za-z0-9][A-Za-z0-9-]*)/(?P<repo>[A-Za-z0-9._-]+)"
    r"(?:/(?P<path>[A-Za-z0-9._/-]+))?$")


class SkillError(Exception):
    """A skill that cannot be used. The message is shown to the author."""


@dataclass
class Skill:
    name: str
    description: str
    body: str
    path: Path                       # the skill's folder
    license: str = ""
    files: list[str] = field(default_factory=list)   # bundled, relative, posix

    @property
    def tokens(self) -> int:
        return len(self.body) // CHARS_PER_TOKEN

    def as_prompt_block(self) -> str:
        lines = [f"## Skill: {self.name}", "", self.body.strip()]
        if self.files:
            shown = self.files[:MAX_LISTED_FILES]
            lines += ["", f"Files bundled with the {self.name} skill - read one "
                          f"with read_skill_file when the instructions above "
                          f"point you to it:"]
            lines += [f"  - {f}" for f in shown]
            if len(self.files) > len(shown):
                lines.append(f"  - ... and {len(self.files) - len(shown)} more")
        return "\n".join(lines)


# ------------------------------------------------------------ parsing ----
def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split a SKILL.md into its frontmatter and its body.

    Not the workflow YAML reader: skill descriptions in the wild are written
    as folded (`>`) and literal (`|-`) block scalars and as plain values that
    contain colons, none of which that reader accepts. Only top-level keys
    are read; anything nested is kept as its raw text.
    """
    text = text.lstrip("﻿")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillError("SKILL.md must start with a '---' frontmatter block.")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise SkillError("The frontmatter block is never closed with '---'.") from None

    meta: dict[str, str] = {}
    key, style, buf = "", "", []

    def flush() -> None:
        if not key:
            return
        if style.startswith("|"):
            # Literal blocks keep their line breaks but lose the common indent.
            pad = min((len(ln) - len(ln.lstrip()) for ln in buf if ln.strip()),
                      default=0)
            meta[key] = "\n".join(ln[pad:] for ln in buf).strip()
        else:
            meta[key] = " ".join(part.strip() for part in buf if part.strip())

    for line in lines[1:end]:
        if not line.strip():
            if key:
                buf.append("")
            continue
        if not line.startswith((" ", "\t")) and not line.lstrip().startswith("#"):
            head, sep, rest = line.partition(":")
            if not sep:
                raise SkillError(f"Frontmatter line is not 'key: value': {line!r}")
            flush()
            key, rest = head.strip(), rest.strip()
            if rest[:1] in (">", "|") and len(rest) <= 2:
                style, buf = rest, []
            else:
                if len(rest) > 1 and rest[0] in "\"'" and rest[-1] == rest[0]:
                    rest = rest[1:-1]
                style, buf = "", [rest]
        elif key:
            buf.append(line.strip() if not style.startswith("|") else line)
    flush()
    return meta, "\n".join(lines[end + 1:]).strip()


def load_skill(folder: Path) -> Skill:
    manifest = folder / "SKILL.md"
    if not manifest.is_file():
        raise SkillError("no SKILL.md")
    meta, body = parse_frontmatter(manifest.read_text(encoding="utf-8"))
    name = meta.get("name", "").strip() or folder.name
    if not _NAME.match(name):
        raise SkillError(
            f"name '{name}' must be lowercase letters, digits and hyphens.")
    description = meta.get("description", "").strip()
    if not description:
        raise SkillError("missing 'description'")
    if not body:
        raise SkillError("SKILL.md has no instructions after the frontmatter.")
    files = sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and not p.is_symlink() and p.name != "SKILL.md"
        and not any(part.startswith(".") for part in p.relative_to(folder).parts))
    return Skill(name=name, description=description, body=body, path=folder,
                 license=meta.get("license", ""), files=files)


def load_skills(dirs: list[Path] | None = None) -> tuple[dict[str, Skill], list[str]]:
    """Every usable skill, plus a line for each one that could not be read.

    Personal skills in ~/.forge/skills load first and the project's ./skills
    second, so a project can pin its own version of a skill by name - the same
    override rule agents follow.
    """
    skills: dict[str, Skill] = {}
    problems: list[str] = []
    for root in dirs if dirs is not None else [HOME_SKILLS_DIR, SKILLS_DIR]:
        if not root.is_dir():
            continue
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            if not (folder / "SKILL.md").is_file():
                continue
            try:
                skill = load_skill(folder)
                skills[skill.name] = skill
            except Exception as e:                              # noqa: BLE001
                problems.append(f"{folder.name}: {e}")
    return skills, problems


# ------------------------------------------------------- prompt assembly ----
def resolve(names: list[str], available: dict[str, Skill]) -> list[Skill]:
    """Names to skills, in order, without repeats. Unknown names are fatal:
    a step that silently runs without the instructions its author asked for
    produces confident, wrong work."""
    out: list[Skill] = []
    for name in names:
        name = str(name).strip()
        if not name or any(s.name == name for s in out):
            continue
        if name not in available:
            have = ", ".join(sorted(available)) or "none installed"
            raise SkillError(
                f"There is no skill called '{name}'. Available: {have}. "
                f"Skills live in ./skills/<name>/SKILL.md.")
        out.append(available[name])
    return out


def budget_problem(skills: list[Skill], context_window: int) -> tuple[str, bool]:
    """Whether these skills fit the model. Returns (message, fatal).

    A skill is paid for on every round of a step's tool loop, so one that
    takes half the window leaves no room to do the work it describes.
    """
    total = sum(s.tokens for s in skills)
    if not skills or context_window <= 0:
        return "", False
    names = ", ".join(s.name for s in skills)
    if total > context_window // 2:
        return (f"The skills on this step ({names}) are about {total:,} tokens, "
                f"more than half of the {context_window:,}-token context. "
                f"Use fewer, trim them, or raise the context window."), True
    if total > context_window // 4:
        return (f"The skills on this step ({names}) take about {total:,} of "
                f"{context_window:,} context tokens, leaving little room to "
                f"work."), False
    return "", False


def compose(role_prompt: str, skills: list[Skill]) -> str:
    if not skills:
        return role_prompt
    blocks = "\n\n".join(s.as_prompt_block() for s in skills)
    return (f"{role_prompt}\n\n"
            f"Follow the skill instructions below wherever they apply to the "
            f"task.\n\n{blocks}")


# ---------------------------------------------------------------- tool ----
class ReadSkillFile:
    """Read-only access to the files of the skills one step was given.

    Built per step, so a node cannot reach a skill it did not declare.
    """

    spec = ToolSpec(
        name="read_skill_file",
        description=("Read a reference file bundled with one of your skills. "
                     "Only the files listed under that skill can be read."),
        parameters={
            "type": "object",
            "properties": {
                "skill": {"type": "string",
                          "description": "The skill's name."},
                "path": {"type": "string",
                         "description": "The file's path as listed, e.g. "
                                        "'references/checklist.md'."},
            },
            "required": ["skill", "path"],
        },
    )

    def __init__(self, skills: list[Skill]):
        self.skills = {s.name: s for s in skills}

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args.get("skill", "")).strip()
        rel = str(args.get("path", "")).strip()
        if not name and len(self.skills) == 1:
            name = next(iter(self.skills))
        skill = self.skills.get(name)
        if skill is None:
            return ToolResult(False, error=(
                f"'{name}' is not one of your skills. Yours: "
                f"{', '.join(sorted(self.skills))}."))
        if rel not in skill.files:
            return ToolResult(False, error=(
                f"The {name} skill has no file '{rel}'. Its files: "
                f"{', '.join(skill.files[:MAX_LISTED_FILES]) or 'none'}."))
        try:
            target = safe_path(skill.path, rel)
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return ToolResult(False, error=f"'{rel}' is not a text file.")
        except (OSError, ValueError) as e:
            return ToolResult(False, error=f"Could not read '{rel}': {e}")
        if len(text) > MAX_FILE_CHARS:
            text = (f"{text[:MAX_FILE_CHARS]}\n\n... [file truncated at "
                    f"{MAX_FILE_CHARS:,} characters] ...")
        return ToolResult(True, output=text or "(empty file)")


# ----------------------------------------------------------- installing ----
def install(source: str, *, dest: Path | None = None) -> Skill:
    """Copy a skill into ./skills from a local folder or a GitHub path.

    `source` is either a directory containing SKILL.md, or
    `owner/repo/path/to/skill` on GitHub - for example
    `anthropics/skills/skills/mcp-builder`. The copy is plain files: nothing
    is run, symlinks are dropped, and an existing skill is never overwritten.
    """
    dest = dest or SKILLS_DIR
    local = Path(source).expanduser()
    if local.is_dir():
        return _install_from(local, dest)

    match = _GITHUB_SOURCE.match(source.strip().removeprefix("https://github.com/"))
    if not match or ".." in source:
        raise SkillError(
            f"'{source}' is neither a folder here nor a GitHub path like "
            f"'anthropics/skills/skills/mcp-builder'.")
    if shutil.which("git") is None:
        raise SkillError("git is needed to fetch a skill from GitHub, and is "
                         "not installed.")
    url = f"https://github.com/{match['owner']}/{match['repo']}.git"
    with tempfile.TemporaryDirectory(prefix="forge-skill-") as tmp:
        try:
            done = subprocess.run(
                ["git", "clone", "--depth", "1", "--quiet", url, "repo"],
                cwd=tmp, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            raise SkillError(f"Fetching {url} took too long and was stopped.") from None
        if done.returncode != 0:
            detail = (done.stderr or "").strip().splitlines()[-1:] or ["no detail"]
            raise SkillError(f"Could not fetch {url}: {detail[0]}")
        folder = Path(tmp) / "repo" / (match["path"] or "")
        if not (folder / "SKILL.md").is_file():
            found = sorted(p.parent.relative_to(Path(tmp) / "repo").as_posix()
                           for p in (Path(tmp) / "repo").rglob("SKILL.md"))
            hint = (" Skills in that repository: " + ", ".join(found[:30])
                    if found else "")
            raise SkillError(f"There is no SKILL.md at '{match['path'] or '.'}' "
                             f"in {match['owner']}/{match['repo']}.{hint}")
        return _install_from(folder, dest)


def _install_from(folder: Path, dest: Path) -> Skill:
    skill = load_skill(folder)          # refuse to install what cannot load
    target = dest / skill.name
    if target.exists():
        raise SkillError(f"A skill is already installed at {target}. Remove "
                         f"it first if you want to replace it.")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        folder, target, symlinks=True,
        ignore=lambda d, names: [n for n in names
                                 if n == ".git" or (Path(d) / n).is_symlink()])
    return load_skill(target)
