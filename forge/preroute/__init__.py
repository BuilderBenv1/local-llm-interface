"""The no-model route: decide whether a step needs a model at all.

Runs before any engine is chosen, cheapest first:

  1. exact cache   - this exact request was answered before, and accepted
  2. code          - a plain Python function owns this kind of request
  3. classifier    - a closed question a small classifier can pick from

If none applies, the caller carries on to its engine exactly as before.
Every answer given here still writes a ledger row (route_kind cache / code /
classifier, cost 0), so savings are measured, not assumed.
"""
from forge.preroute.stage import Answer, Request, decide, remember  # noqa: F401
