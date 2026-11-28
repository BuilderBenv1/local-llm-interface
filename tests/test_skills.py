"""Agent Skills checks. No model, no network - runs in under a second."""
import asyncio
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from forge import skills
from forge.harness.graph import from_dict
from forge.tools.base import ToolContext

fails = 0


def check(label, ok, extra=""):
    global fails
    if not ok:
        fails += 1
    print(f"  {'PASS' if ok else 'FAIL'}  {label:34} {extra}")


# --- frontmatter ------------------------------------------------------------
# Each shape below is how a published skill actually writes its description.
meta, body = skills.parse_frontmatter(
    "---\nname: a\ndescription: Use when: the task has colons\n---\n\n# Body\n")
check("plain value keeps its colons",
      meta["description"] == "Use when: the task has colons", repr(meta))
check("body is separated", body == "# Body", repr(body))

meta, _ = skills.parse_frontmatter(
    "---\nname: a\ndescription: >\n  Folded across\n  two lines.\nlicense: MIT\n---\nx")
check("folded block joins lines",
      meta["description"] == "Folded across two lines.", repr(meta))
check("key after a block is read", meta.get("license") == "MIT", repr(meta))

meta, _ = skills.parse_frontmatter(
    "---\nname: a\ndescription: |-\n  Line one\n  TRIGGER - when: x\n---\nx")
check("literal block keeps line breaks",
      meta["description"] == "Line one\nTRIGGER - when: x", repr(meta))

for bad, why in [("no frontmatter", "no fence"), ("---\nname: a\n", "unclosed")]:
    try:
        skills.parse_frontmatter(bad)
        check(f"rejects {why}", False)
    except skills.SkillError:
        check(f"rejects {why}", True)

# --- loading ----------------------------------------------------------------
tmp = pathlib.Path(tempfile.mkdtemp())
personal, project = tmp / "home", tmp / "proj"


def make(root, folder, text, extra=None):
    d = root / folder
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(text, encoding="utf-8")
    for rel, content in (extra or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(content, encoding="utf-8")
    return d


make(personal, "review", "---\nname: review\ndescription: personal\n---\nold")
make(project, "review", "---\nname: review\ndescription: project\n---\nnew",
     {"references/list.md": "the checklist", ".hidden/x": "no"})
make(project, "broken", "---\nname: broken\n---\nbody")
make(project, "Bad_Name", "---\nname: Bad_Name\ndescription: d\n---\nbody")

loaded, problems = skills.load_skills([personal, project])
check("project overrides personal", loaded["review"].description == "project")
check("bundled files are listed", loaded["review"].files == ["references/list.md"],
      repr(loaded["review"].files))
check("missing description is reported",
      any("broken" in p and "description" in p for p in problems), repr(problems))
check("bad name is reported", any("Bad_Name" in p for p in problems), repr(problems))
check("broken skills are not loaded", set(loaded) == {"review"}, repr(set(loaded)))

# --- resolving and budget ---------------------------------------------------
picked = skills.resolve(["review", "review"], loaded)
check("repeats collapse", len(picked) == 1)
try:
    skills.resolve(["nope"], loaded)
    check("unknown skill is fatal", False)
except skills.SkillError as e:
    check("unknown skill is fatal", "review" in str(e), str(e)[:60])

prompt = skills.compose("You review.", picked)
check("body lands in the prompt", "## Skill: review" in prompt and "new" in prompt)
check("files are advertised", "references/list.md" in prompt)
check("no skills, prompt untouched", skills.compose("You review.", []) == "You review.")

big = skills.Skill("big", "d", "x" * 40_000, tmp)
check("oversized skill is fatal", skills.budget_problem([big], 16384)[1] is True)
mid = skills.Skill("mid", "d", "x" * 20_000, tmp)
msg, fatal = skills.budget_problem([mid], 16384)
check("large skill only warns", bool(msg) and not fatal)
check("small skill is silent", skills.budget_problem(picked, 16384) == ("", False))

# --- the file tool ----------------------------------------------------------
tool = skills.ReadSkillFile(picked)
ctx = ToolContext(workspace=tmp, run_id="t")
run = lambda a: asyncio.run(tool.run(a, ctx))                   # noqa: E731

ok = run({"skill": "review", "path": "references/list.md"})
check("reads a bundled file", ok.ok and ok.output == "the checklist", ok.error)
check("skill name is optional for one",
      run({"path": "references/list.md"}).ok)
check("refuses the manifest's siblings", not run(
    {"skill": "review", "path": "../broken/SKILL.md"}).ok)
check("refuses hidden files", not run({"skill": "review", "path": ".hidden/x"}).ok)
check("refuses another skill", not run({"skill": "broken", "path": "SKILL.md"}).ok)

# --- installing -------------------------------------------------------------
dest = tmp / "installed"
src = make(tmp / "src", "fresh", "---\nname: fresh\ndescription: d\n---\nbody",
           {"scripts/run.py": "print(1)"})
installed = skills.install(str(src), dest=dest)
check("installs from a folder", (dest / "fresh" / "scripts" / "run.py").is_file())
check("installed skill loads", installed.name == "fresh")
try:
    skills.install(str(src), dest=dest)
    check("never overwrites", False)
except skills.SkillError:
    check("never overwrites", True)
for bad in ["not a source", "../../etc", "owner"]:
    try:
        skills.install(bad, dest=dest)
        check(f"rejects source {bad!r}", False)
    except skills.SkillError:
        check(f"rejects source {bad!r}", True)

# --- workflow wiring --------------------------------------------------------
wf = from_dict({"name": "w", "nodes": [
    {"id": "r", "kind": "agent", "prompt": "review", "skills": ["review"]}]})
check("nodes accept skills", wf.nodes[0].skills == ["review"])

# --- the skill this repository ships ---------------------------------------
shipped, shipped_problems = skills.load_skills(
    [pathlib.Path(__file__).resolve().parents[1] / "skills"])
check("shipped skills all load", not shipped_problems, repr(shipped_problems))
check("code-review is shipped", "code-review" in shipped)

print()
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
