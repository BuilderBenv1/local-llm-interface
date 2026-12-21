$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$p = 'forge\llm.py'
Copy-Item -LiteralPath $p -Destination "$p.bak" -Force

function Patch([string]$old, [string]$new, [string]$marker) {
    $t = [IO.File]::ReadAllText((Resolve-Path 'forge\llm.py').Path)
    if ($t.Contains($marker)) { Write-Host '  skip (applied)'; return }
    if (([regex]::Matches($t, [regex]::Escape($old))).Count -ne 1) { throw "anchor: $marker" }
    [IO.File]::WriteAllText((Resolve-Path 'forge\llm.py').Path, $t.Replace($old, $new),
        (New-Object Text.UTF8Encoding($false)))
    Write-Host "  patched: $marker"
}

Patch @'
    async def _once(self, model, messages, ctx, predict, temperature, top_p,
                    think, stop, on_text) -> Completion:
'@ @'
    async def _once(self, model, messages, ctx, predict, temperature, top_p,
                    think, stop, on_text,
                    tools: list[dict] | None = None) -> Completion:
'@ 'tools: list[dict] | None = None'

Patch @'
        if stop:
            body["options"]["stop"] = stop
'@ @'
        if tools:
            body["tools"] = tools
        if stop:
            body["options"]["stop"] = stop
'@ 'body["tools"] = tools'

Patch @'
                if c := msg.get("content"):
                    out.text += c
                    if on_text:
                        on_text(c)
'@ @'
                if c := msg.get("content"):
                    out.text += c
                    if on_text:
                        on_text(c)
                for call in msg.get("tool_calls") or ():
                    fn = call.get("function") or {}
                    called = fn.get("name")
                    if not called:
                        continue
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args or "{}")
                        except ValueError:
                            raw_args = {}
                    out.tool_calls.append({"name": called,
                                           "args": raw_args or {}})
'@ 'out.tool_calls.append'

C:\Python314\python.exe -m pytest -q