$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$utf8  = New-Object Text.UTF8Encoding($false)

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

function WriteFile([string]$path, [string]$text) {
    if (Test-Path -LiteralPath $path) {
        Copy-Item -LiteralPath $path -Destination "$path.$stamp.bak" -Force
    }
    [IO.File]::WriteAllText((Join-Path (Get-Location) $path), $text, $utf8)
    Write-Host "  wrote    $path"
}

$py = if (Test-Path 'C:\Projects\forge\.venv\Scripts\python.exe') {
    'C:\Projects\forge\.venv\Scripts\python.exe'
} else { 'python' }

Write-Host "`n1/3  numbered old_text" -ForegroundColor Cyan
$old = @'
def _apply_edit(text: str, old: str, new: str) -> tuple[str | None, str]:
'@
$new = @'
def _numbered(block: str) -> bool:
    """True if the block carries `12: ` prefixes from read_file output."""
    for ln in block.splitlines():
        head, sep, _ = ln.lstrip().partition(": ")
        if sep and head.isdigit():
            return True
    return False


def _un_number(block: str) -> str:
    """Strip read_file's `12: ` prefixes, keeping the code's indentation."""
    out = []
    for ln in block.splitlines():
        head, sep, rest = ln.lstrip().partition(": ")
        out.append(rest if sep and head.isdigit() else ln)
    return "\n".join(out)


def _apply_edit(text: str, old: str, new: str) -> tuple[str | None, str]:
'@
Step 'helpers' 'forge/tools/files.py' '_un_number' $old $new

$old = @'
    still anchored on the full block, so it cannot match something unrelated.
    """
'@
$new = @'
    still anchored on the full block, so it cannot match something unrelated.
    """
    # read_file prints `12: code`, and models copy those prefixes into
    # old_text. Drop them from both sides before anything else is tried, or
    # the exact and whitespace passes can never match.
    if _numbered(old):
        old = _un_number(old)
        new = _un_number(new)
'@
Step 'hook' 'forge/tools/files.py' 'if _numbered(old):' $old $new

Write-Host "`n2/3  workflow prompt" -ForegroundColor Cyan
$old = @'
      One tool call per reply, inside a fenced block, nothing outside it.
'@
$new = @'
      When a command contains a pipe or a redirect, pass shell: true.

      One tool call per reply, inside a fenced block, nothing outside it.
'@
Step 'shell hint' 'workflows/self-build.yaml' 'pass shell: true' $old $new

Write-Host "`n3/3  test" -ForegroundColor Cyan
WriteFile 'tests/check_edit_numbers.py' @'
"""edit_file must accept old_text copied straight out of read_file output.

read_file prints `12: code`; models copy those prefixes verbatim. Without
stripping them no edit can ever match.

Run directly: python tests/check_edit_numbers.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.tools.files import _apply_edit, _numbered, _un_number

SRC = "class A:\n    x = 1\n"


def main() -> int:
    assert _numbered("12: class A:")
    assert not _numbered("class A:")
    assert _un_number("12: class A:\n13:     x = 1") == "class A:\n    x = 1"

    mode, out = _apply_edit(SRC, "1: class A:\n2:     x = 1", "class B:\n    x = 2")
    assert mode, "numbered old_text did not match"
    assert "class B" in out and "class A" not in out, out

    # The unnumbered path must be untouched.
    mode, out = _apply_edit(SRC, "class A:", "class C:")
    assert mode == "exact", mode
    assert "class C" in out

    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'@

Write-Host "`n--- pytest ---" -ForegroundColor Yellow
& $py -m pytest -q