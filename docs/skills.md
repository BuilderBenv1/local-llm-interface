# Skills

A skill is a folder of instructions a step can be handed. Forge reads the
open [Agent Skills](https://github.com/anthropics/skills) format, so skills
written for Claude work here and the other way round.

```
skills/
  code-review/
    SKILL.md                    frontmatter (name, description) + instructions
    references/
      defect-classes.md         optional files the instructions point to
```

```markdown
---
name: code-review
description: Review code for correctness bugs and report findings ...
---

# Code review
1. List the files, then read each one you will comment on.
...
```

## Using one

Name it on a node, or on an agent so every step using that agent gets it:

```yaml
nodes:
  - id: review
    kind: agent
    agent: reviewer
    skills: [code-review]
    tools: [list_files, read_file]
    prompt: Review the code under {{path}}.
```

```yaml
# agents/reviewer.yaml
name: reviewer
skills: [code-review]
prompt: |
  You check work against what was asked.
```

## What happens at run time

- **The workflow chooses, not the model.** In Claude the model reads every
  skill's description and decides which to load. Forge puts the declared
  skills' instructions straight into that step's prompt. A small local model
  is not asked to make a routing decision, and a step with no `skills:` pays
  nothing.
- **Bundled files are read on demand.** They are listed in the prompt, and the
  step gets a `read_skill_file` tool that can read only those files, only for
  the skills it declared. Each read counts against `max_tool_calls`.
- **Nothing a skill ships is executed.** Scripts in a skill are text to Forge.
  If a step should run one, copy it into the workspace and allow the command
  the usual way.
- **Size is checked against the context window.** A skill is paid for on every
  round of a step's tool loop. Over a quarter of the window is a warning on the
  run; over half fails the step with a message saying why.
- **A missing skill fails the step**, and `forge validate` catches it before
  the run starts.

## Installing

```
python -m forge.cli skills                                    # what is installed
python -m forge.cli skills add path/to/a-skill-folder
python -m forge.cli skills add anthropics/skills/skills/mcp-builder
```

`add` copies plain files into `./skills/<name>/`. It never overwrites an
existing skill and drops symlinks. Skills in `~/.forge/skills/` are available
to every project; one in `./skills` with the same name wins.

Check a skill's licence before committing it to your own repository - `add`
prints it. Several of Anthropic's published skills are source-available
rather than open source.

## Writing for a local model

Skills written for Claude assume a large model and a large window. They load
here, but the ones that work well on an 8B model are short: a numbered method,
an exact output format, and a handful of rules. `forge skills` shows each
skill's approximate token cost. Keep long reference material in bundled files
rather than in SKILL.md, so it is only read when needed.
