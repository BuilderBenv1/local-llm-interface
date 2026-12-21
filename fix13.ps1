$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$p = (Resolve-Path 'forge\tools\files.py').Path
Copy-Item -LiteralPath $p -Destination "$p.bak" -Force
$t = [IO.File]::ReadAllText($p)

function Rep([string]$old, [string]$new) {
    $script:t = [IO.File]::ReadAllText((Resolve-Path 'forge\tools\files.py').Path)
    if (([regex]::Matches($script:t, [regex]::Escape($old))).Count -ne 1) { throw "anchor: $old" }
    $script:t = $script:t.Replace($old, $new)
    [IO.File]::WriteAllText((Resolve-Path 'forge\tools\files.py').Path, $script:t,
        (New-Object Text.UTF8Encoding($false)))
    Write-Host '  patched'
}

Rep @'
    if prefix.strip():
        return new                      # mid-line match: indent already in place
    base = prefix + old[:len(old) - len(old.lstrip())]
'@ @'
    if prefix.strip():
        # Mid-line match: the first line continues an existing line, so it is
        # left unindented; later lines align under the match.
        base = " " * len(prefix)
        mid = True
    else:
        base = prefix + old[:len(old) - len(old.lstrip())]
        mid = False
'@

Rep @'
    out = []
    depth = 0
    for ln in new.splitlines():
        body = ln.strip()
'@ @'
    out = []
    depth = 0
    for i, ln in enumerate(new.splitlines()):
        body = ln.strip()
'@

Rep @'
        out.append(" " * (len(base) + depth * 4) + body)
'@ @'
        indent = len(base) + depth * 4
        out.append(" " * (0 if (i == 0 and mid) else indent) + body)
'@

C:\Python314\python.exe tests\check_edit_numbers.py
C:\Python314\python.exe -m pytest -q