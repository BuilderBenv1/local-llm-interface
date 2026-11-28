---
name: code-review
description: Review code for correctness bugs and report findings with file, line and evidence. Use on a step that reads source files and must say what is wrong, not rewrite it.
license: MIT
---

# Code review

Review for defects that change what the code does. Style is out of scope
unless it hides a bug.

## Method

1. List the files, then read each one you will comment on. Never review a
   file you have not read in this step.
2. For each file, look for the defect classes in
   `references/defect-classes.md`. Read that file once before you start.
3. For every suspected defect, find the line that proves it. If you cannot
   point at a line, drop the finding.
4. Where a test or a command can confirm a finding, run it and quote the
   output.

## Report format

One finding per block, most severe first:

```
[severity] path/to/file.py:LINE - one-sentence statement of the defect
Evidence: the line or output that shows it
Trigger: the input or state that makes it go wrong
```

Severity is `high` (wrong result, data loss, crash on normal input),
`medium` (wrong on an edge case), or `low` (latent, needs unusual state).

## Rules

- Report only what you verified in the files. No "might", no "consider".
- Do not propose rewrites. State the defect; the fix is someone else's step.
- If you found nothing, say "No defects found" and list the files you read.
