$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$p = 'forge\tools\files.py'
$t = Get-Content -Raw -LiteralPath $p
if ($t.Contains('depth * 4')) { Write-Host 'already applied'; exit 0 }
Copy-Item -LiteralPath $p -Destination "$p.bak" -Force
$old = @'
def _apply_edit(text: str, old: str, new: str) -> tuple[str | None, str]:
'@
$new = @'
def _reindent(text: str, old: str, new: str) -> str:
    """Rebuild `new`'s indentation from its own syntax.

    Models write whole replacement blocks at column 0, or mix tabs and spaces.
    Shifting relative to the first line cannot fix that, so the block is
    re-derived instead: a line ending in `:` opens a level, a closer or an
    `else`-family line closes one. Only used when the plain replacement fails
    to parse, so a correct block is never touched.
    """
    at = text.find(old)
    line_start = text.rfind("\n", 0, at) + 1
    prefix = text[line_start:at]
    if prefix.strip():
        return new                      # mid-line match: indent already in place
    base = prefix + old[:len(old) - len(old.lstrip())]
    out = []
    depth = 0
    for ln in new.splitlines():
        body = ln.strip()
        if not body:
            out.append("")
            continue
        if body.startswith((")", "]", "}", "else", "elif", "except", "finally")):
            depth = max(depth - 1, 0)
        out.append(" " * (len(base) + depth * 4) + body)
        if body.endswith(":"):
            depth += 1
    return "\n".join(out)


def _apply_edit(text: str, old: str, new: str) -> tuple[str | None, str]:
'@
if (-not $t.Contains($old)) { throw 'anchor not found' }
Set-Content -LiteralPath $p -Value $t.Replace($old, $new) -NoNewline
Write-Host "patched $p"
C:\Python314\python.exe -m pytest -q