# Context strategy and prompt version

The router's decision used to be "which engine". It's now
`(engine, model, context_strategy, prompt_version)`, and all four are
recorded on every ledger row.

## Strategies

| strategy | what is sent | where it runs |
|---|---|---|
| `full` | every stored turn, plus notes from any earlier compaction. **The default, and the behaviour before this existed** | chat, workflow steps |
| `trimmed` | the system prompt and the last *N* exchanges. No notes; older turns stay in the transcript but are not sent | chat, workflow steps (keeps system + task + the last *N* tool-loop exchanges) |
| `summary` | rolling notes plus the last *N* exchanges, compacting every turn rather than waiting for the window to fill. Uses the existing `chat.compact`, and the summarising call is a ledger child of the turn, so its cost counts towards that task | chat only |
| `engine_session` | the new message only. Claude and Kimi keep their own transcripts | Claude, Kimi; always |

A strategy that a surface can't run falls back to `full`, and the ledger
records `full`, because that is what actually ran. The overflow safety net
(compact when the prompt would exceed the window) still applies under every
strategy.

## Configuring

Per task type, in `~/.forge/config.json`. Chat turns are task type `unknown`:

```json
{
  "context": {
    "task_types": {
      "unknown": { "strategy": "trimmed", "turns": 4 },
      "summarisation": "trimmed"
    }
  }
}
```

With nothing configured, everything is `full` and nothing changes.

## Prompt version

A 12-hex hash of the system prompt plus template Forge sends: `SYSTEM` plus
the tool protocol in chat, and the agent's prompt in workflows. It is carried
on the routing decision (`Decision.prompt_version`) and on every ledger row,
and it is part of the exact-cache key, so editing a prompt never serves
answers written for the old one.

## Provider prompt caching

Claude runs through the Claude Code CLI, which caches stable prefixes
(system prompt, tool definitions) itself. Forge can't place cache breakpoints
without moving to the API and an API key. What Forge does is record what the
CLI reports: `cache_read_tokens` and `cache_write_tokens` (migration 003),
next to `input_tokens`, which excludes them. Without these, a resumed session
looks almost free when repriced. If the CLI dies before its usage report,
tokens and cost are recorded as NULL (unknown), not zero.

Ollama reuses its KV cache but doesn't report it, and Kimi reports nothing,
so both are NULL.
