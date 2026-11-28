# Defect classes to check

Work through these in order for each file.

1. **Boundaries** - off-by-one in ranges and slices, empty input, a single
   item, the last item, zero and negative numbers.
2. **Missing values** - `None`, missing dictionary keys, empty strings and
   absent files used without a check.
3. **Error paths** - exceptions swallowed with a bare `except`, errors turned
   into a success value, cleanup skipped when something raises.
4. **State** - a mutable default argument, a shared object modified in a
   loop, a variable reused after its meaning changed.
5. **Conditions** - inverted tests, `and`/`or` mixed up, a comparison against
   the wrong variable, a branch that can never run.
6. **Resources** - files, connections and processes opened but not closed;
   timeouts missing on anything that waits.
7. **Inputs from outside** - paths, commands, SQL and URLs built from
   unchecked input.
8. **Tests** - a test that cannot fail, asserts on the wrong value, or does
   not exercise the code it names.
