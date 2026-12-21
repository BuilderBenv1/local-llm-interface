$ErrorActionPreference = 'Stop'
Set-Location C:\Projects\forge

function Rep([string]$file, [string]$old, [string]$new) {
    $t = [IO.File]::ReadAllText((Resolve-Path $file).Path)
    $o = $old -replace "`r`n", "`n"
    if (-not $t.Contains($o)) { $t2 = $t -replace "`r`n", "`n"; $t = $t2 }
    if (-not $t.Contains($o)) { throw "anchor in $file" }
    $t = $t.Replace($o, ($new -replace "`r`n", "`n"))
    [IO.File]::WriteAllText((Resolve-Path $file).Path, $t, (New-Object Text.UTF8Encoding($false)))
    Write-Host "  patched $file"
}

Rep 'forge/tools/browser.py' @'
    async def close(self) -> None:
        """Close the browser context."""
        await self._close_browser()
'@ @'
    async def close(self) -> None:
        """Close the browser context. Safe to call twice, and at shutdown."""
        try:
            await self._close_browser()
        except Exception:                                   # noqa: BLE001
            pass
'@

Rep 'forge/tools/browser.py' @'
def build_browser_tools() -> list[Any]:
'@ @'
MANAGER = _BrowserManager()


def build_browser_tools() -> list[Any]:
'@

Rep 'forge/tools/browser.py' @'
    manager = _BrowserManager()
'@ @'
    manager = MANAGER
'@

Rep 'forge/tools/registry.py' @'
    manager = browser._BrowserManager()
    for tool in (browser.BrowserOpen(manager), browser.BrowserShot(manager),
                 browser.BrowserClick(manager), browser.BrowserFill(manager),
                 browser.BrowserClose(manager)):
        reg.register(tool)
'@ @'
    for tool in browser.build_browser_tools():
        reg.register(tool)
'@

Rep 'forge/server/app.py' 'from forge.tools.browser import _BrowserManager, build_browser_tools' 'from forge.tools.browser import MANAGER, build_browser_tools'

Rep 'forge/server/app.py' @'
        await engine.aclose()
'@ @'
        await MANAGER.close()
        await engine.aclose()
'@

C:\Python314\python.exe -m pytest -q