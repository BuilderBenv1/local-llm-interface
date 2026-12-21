$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$p = (Resolve-Path 'forge\llm.py').Path
Copy-Item -LiteralPath $p -Destination "$p.bak" -Force
$t = [IO.File]::ReadAllText($p)
$old = @'
        max_continuations: int = 6,
    ) -> Completion:
'@
$new = @'
        tools: list[dict] | None = None,
        max_continuations: int = 6,
    ) -> Completion:
'@
if (([regex]::Matches($t, [regex]::Escape($old))).Count -ne 1) { throw 'anchor' }
[IO.File]::WriteAllText($p, $t.Replace($old, $new), (New-Object Text.UTF8Encoding($false)))
Write-Host 'patched chat signature'
C:\Python314\python.exe -c "import inspect, forge.llm as m; print('tools' in inspect.signature(m.Engine.chat).parameters)"
C:\Python314\python.exe -m pytest -q