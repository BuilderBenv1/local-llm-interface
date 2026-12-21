$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$utf8  = New-Object Text.UTF8Encoding($false)
$py    = 'C:\Python314\python.exe'

function Patch([string]$path, [string]$old, [string]$new) {
    $text = Get-Content -Raw -LiteralPath $path
    $o = $old; $n = $new
    if (-not $text.Contains($o)) {
        $o = $old -replace "`r`n", "`n"
        $n = $new -replace "`r`n", "`n"
    }
    $hits = ([regex]::Matches($text, [regex]::Escape($o))).Count
    if ($hits -ne 1) { throw "$path : anchor matched $hits times, expected 1" }
    Copy-Item -LiteralPath $path -Destination "$path.$stamp.bak" -Force
    Set-Content -LiteralPath $path -Value $text.Replace($o, $n) -NoNewline
    Write-Host "  patched  $path"
}

function Step([string]$label, [string]$file, [string]$marker, [string]$old, [string]$new) {
    if ((Get-Content -Raw -LiteralPath $file).Contains($marker)) {
        Write-Host "  skip     $label (already applied)"
        return
    }
    Patch $file $old $new
}

# Accepts several possible anchor variants and uses whichever is present once.
function StepAny([string]$label, [string]$file, [string]$marker, [string[]]$olds, [string]$new) {
    if ((Get-Content -Raw -LiteralPath $file).Contains($marker)) {
        Write-Host "  skip     $label (already applied)"
        return
    }
    $text = Get-Content -Raw -LiteralPath $file
    foreach ($cand in $olds) {
        foreach ($v in @($cand, ($cand -replace "`r`n", "`n"))) {
            if (([regex]::Matches($text, [regex]::Escape($v))).Count -eq 1) {
                Patch $file $v $new
                return
            }
        }
    }
    throw "$file : none of $($olds.Count) anchors matched once"
}

Write-Host "`n1/2  reindent, gated on real breakage" -ForegroundColor Cyan
$old = @'
def _apply_edit(text: str, old: str, new: str) -> tuple[str | None, str]:
'@
$new = @'
def _parses(src: str) -> bool:
    """True if src is valid Python. False for YAML, Markdown and the rest."""
    import ast
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def _reindent(text: str, old: str, new: str) -> str:
    """Give `new` the same leading indent as the block it is replacing.

    Models routinely write new_text at column 0 while the target sits inside a
    class or function, which compiles to an unexpected-indent error. The exact
    match has already proved where the block is, so shift the replacement to
    suit instead of rejecting it.
    """
    at = text.find(old)
    line_start = text.rfind("\n", 0, at) + 1
    prefix = text[line_start:at]
    if prefix.strip():
        return new                      # mid-line match: indent already in place
    want = prefix + old[:len(old) - len(old.lstrip())]
    have = new[:len(new) - len(new.lstrip())]
    delta = len(want) - len(have)
    if delta == 0:
        return new
    out = []
    for ln in new.splitlines():
        if not ln.strip():
            out.append(ln)
        elif delta > 0:
            out.append(" " * delta + ln)
        else:
            cut = min(-delta, len(ln) - len(ln.lstrip()))
            out.append(ln[cut:])
    return "\n".join(out)


def _apply_edit(text: str, old: str, new: str) -> tuple[str | None, str]:
'@
Step 'reindent' 'forge/tools/files.py' 'def _parses' $old $new

Write-Host "`n2/2  exact match decides by parse" -ForegroundColor Cyan
$olds = @(
@'
    if count == 1:
        return "exact", text.replace(old, _reindent(text, old, new), 1)
'@,
@'
    if count == 1:
        return "exact", text.replace(old, new)
'@
)
$new = @'
    if count == 1:
        plain = text.replace(old, new, 1)
        if not _parses(text):
            return "exact", plain        # not Python; leave the text alone
        if _parses(plain):
            return "exact", plain
        # The replacement broke the parse. Retry at the block's own indent.
        shifted = text.replace(old, _reindent(text, old, new), 1)
        return ("re-indented" if _parses(shifted) else "exact"), shifted
'@
StepAny 'exact gate' 'forge/tools/files.py' 'return ("re-indented"' $olds $new

Write-Host "`n--- pytest ---" -ForegroundColor Yellow
& $py -m pytest -q