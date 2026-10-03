# Savings reports

A savings report compares what a task type actually cost per task against a
pinned **baseline**, and always shows the acceptance rate next to each
saving, so a cost drop that came with worse answers is visible.

## Baselines

Pin one per task type in the **Costs → Savings** panel, or with
`POST /api/ledger/baselines`:

| kind | meaning | label |
|---|---|---|
| `model` | "What if every task had gone to this model?" Each task's own recorded tokens are repriced at that model's list rates. | **estimate** |
| `period` | "What did a task cost before the change?" The measured mean cost per task, and the acceptance rate, over a fixed date range. | measured |

```json
{"task_type": "coding", "kind": "model",  "model": "claude:opus"}
{"task_type": "writing", "kind": "period", "period_start": "2026-08-01", "period_end": "2026-08-31"}
```

Pinning a new baseline retires the old one (`retired_at`) rather than
deleting it, so a report you have already sent can be traced back to the
baseline it used.

## What gets compared, and what is left out

- Only tasks whose actual cost is known. Kimi reports none, so those tasks
  are counted in `unknown_cost_tasks`.
- For a `model` baseline, only tasks with a token basis can be repriced:
  - Code and classifier answers have no tokens, so they are counted in
    `no_token_basis_tasks`. Pricing them at zero would overstate the saving.
  - A cache hit is repriced at the tokens of the call it reused.
- Cache read and write tokens are priced at the cache rates.
- The token counts come from the model that actually ran, so the repricing is
  an estimate. Local models count tokens with their own tokenizer, and Ollama
  may count only the prompt tokens it had to evaluate, not those it reused.
  That undercounts the baseline, which makes the saving conservative.
- Baseline acceptance for a `model` baseline is what that model actually
  achieved on this task type in the same range. If it ran none, the report
  says **not measured** and doesn't make up a figure.
- A task type whose acceptance fell by more than
  `savings.acceptance_drop_warning` (5 points by default) is flagged ⚠ in
  the UI, the CSV and the Markdown.

## Money

Ledger costs are USD. Claude's are the API-equivalent figures from Claude
Code, not subscription spend. To show GBP, set the rate you want used; it is
printed on every report. Nothing is converted until you set it:

```json
{ "savings": { "gbp_per_usd": 0.74 } }
```

Rates live in `forge/ledger/rates.json` (Anthropic list prices as of
2026-09-25, keyed by the Claude Code aliases the ledger records). Add or
override rows, for example for Kimi, under `"rates"` in
`~/.forge/config.json`. Once the card is older than
`savings.rates_max_age_days` (60 by default), every report containing an
estimate carries a warning in the UI and in the client summary.

"Accepted" in these reports is a coarse signal: the person moved on without
regenerating. It is not a quality judgement, and the client summary says so.

## Exports

- `GET /api/ledger/savings?start=&end=&task_types=a,b&format=csv`: one row
  per task type, with acceptance in the columns next to the costs.
- `...&format=md`: a short Markdown summary for a client. It gives the
  headline saving (or cost increase) with acceptance stated next to it, a
  per-task-type table, and how the figures were worked out (estimates,
  exclusions, the exchange rate).
- Both are linked from the Savings panel.
