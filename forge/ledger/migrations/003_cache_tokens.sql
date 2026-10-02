-- 003: provider prompt-cache tokens.
--
-- Claude Code caches stable prompt prefixes itself, and its usage report
-- splits input into three parts: fresh input (input_tokens), tokens read from
-- the cache, and tokens written to it. Each is priced differently, so a
-- report that reprices a call needs all three. NULL where the engine does not
-- say (Ollama reuses its KV cache but does not report it; Kimi reports
-- nothing).
ALTER TABLE executions ADD COLUMN cache_read_tokens INTEGER;
ALTER TABLE executions ADD COLUMN cache_write_tokens INTEGER;
