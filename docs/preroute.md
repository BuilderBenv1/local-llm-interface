# The no-model route

Before any engine is chosen, `forge/preroute` asks whether the step needs a
model at all. It tries the cheapest option first:

1. **Exact cache.** The same request, with the same prompt version, was
   answered before *and that answer was accepted*.
2. **Code.** A plain Python function owns this kind of request.
3. **Classifier.** A closed question (the step declares its `choices:`) that
   a classifier can answer.

If none of them applies, the step goes to its engine exactly as before.
Every answer given here still writes a ledger row with `route_kind` set to
`cache`, `code` or `classifier` and a cost of `0`. A cache hit's `source_id`
points at the execution it reused.

It runs for local chat turns and workflow agent steps. **Claude and Kimi chat
turns never use it**: those engines keep their own session, and answering a
turn without them leaves their transcript out of step with yours.

## Switching it on

The stage is on by default, but every route in it is opt-in, so out of the
box nothing changes. In `~/.forge/config.json`:

```json
{
  "preroute": {
    "enabled": true,
    "cache": {
      "task_types": { "unknown": 86400, "summarisation": 3600 }
    },
    "code": { "handlers": ["arithmetic"] },
    "classifier": { "backend": "stub", "min_confidence": 0.9 }
  }
}
```

- `cache.task_types` maps a task type to the number of seconds an accepted
  answer may be reused. Chat turns are task type `unknown`.
- To turn the whole stage off, set `"enabled": false` or `FORGE_PREROUTE=0`.

## Cache rules

- The key is a sha256 of the messages actually sent (whitespace collapsed,
  case kept) plus `prompt_version`. It doesn't include the model, so an
  answer accepted from one model is served whichever model is picked now.
- An entry is served only while its execution's outcome is `accepted`. If
  that answer is later regenerated (`retried`), it stops being served
  without any manual invalidation.
- An unjudged answer to the same question never displaces an accepted one:
  entries are keyed on (request, execution), and the newest accepted one is
  served.
- It never applies when tools are offered (the original answer may have
  depended on side effects), or when the last message matches
  `cache.time_sensitive` (today, now, latest, weather, price and so on; the
  pattern is configurable).
- Writes go through the ledger's writer thread. A lookup is one indexed read,
  and it is skipped entirely unless the task type is opted in.
- Because outcomes are written in batches, an answer becomes servable up to
  250ms after the user moves on.

## Code handlers

`forge/preroute/code.py`. A handler is registered against the task types it
owns, and can also claim a request with a cheap check on its text, which is
how it is reached from chat. It can always decline by returning `None`.

```python
from forge.preroute import code
code.register("dates", my_date_fn, task_types=("date_maths",),
              claims=lambda text: "days between" in text.lower())
```

The one shipped handler, `arithmetic`, evaluates `+ - * / // % **` through
Python's `ast` module, never `eval`. It declines runaway exponents and
division by zero.

## Classifier backends

`forge/preroute/classifier.py`. Only a `stub`, which declines everything,
ships. A real backend (an MLX classifier such as laya-mlx, or a small
encoder) is any object with `name` and
`classify(question, choices) -> (choice, confidence) | None`:

```python
from forge.preroute import classifier
classifier.register_backend("laya", lambda: LayaClassifier(...))
```

then `"classifier": {"backend": "laya"}` in config. An answer below
`min_confidence`, or one that is not in `choices`, is discarded and the
model is asked as usual. A workflow step opts in by declaring its options:

```yaml
- id: triage
  kind: agent
  agent: reviewer
  choices: [bug, feature, question]
  prompt: "Classify this issue: {{issue}}"
```
