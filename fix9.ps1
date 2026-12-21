$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$p = (Resolve-Path 'forge\llm.py').Path
Copy-Item -LiteralPath $p -Destination "$p.bak" -Force
$t = [IO.File]::ReadAllText($p)

function Once([string]$old, [string]$new, [string]$marker, [int]$expect) {
    $script:t = [IO.File]::ReadAllText((Resolve-Path 'forge\llm.py').Path)
    if ($script:t.Contains($marker)) { Write-Host '  skip (applied)'; return }
    $n = ([regex]::Matches($script:t, [regex]::Escape($old))).Count
    if ($n -ne $expect) { throw "anchor '$marker' matched $n, expected $expect" }
    $script:t = $script:t.Replace($old, $new)
    [IO.File]::WriteAllText((Resolve-Path 'forge\llm.py').Path, $script:t,
        (New-Object Text.UTF8Encoding($false)))
    Write-Host "  patched: $marker"
}

Once @'
        on_text: Callable[[str], None] | None = None,
        max_continuations: int = 6,
'@ @'
        on_text: Callable[[str], None] | None = None,
        tools: list[dict] | None = None,
        max_continuations: int = 6,
'@ 'tools: list[dict] | None = None' 1

Once @'
            first = await self._once(model, messages, ctx, predict, temperature,
                                     top_p, want_think, stop, on_text)
'@ @'
            first = await self._once(model, messages, ctx, predict, temperature,
                                     top_p, want_think, stop, on_text, tools)
'@ 'stop, on_text, tools)' 2

C:\Python314\python.exe -m pytest -q
C:\Python314\python.exe -c "import inspect, forge.llm as m; print('tools' in inspect.signature(m.Engine.chat).parameters)"