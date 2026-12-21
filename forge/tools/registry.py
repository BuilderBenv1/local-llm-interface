"""Assembling the tool set for a run.

Every capability a node can be given is registered here, so this file is the
one place a tool can be silently lost from. tests/test_registry.py asserts the
full set, because deleting a line here fails somewhere else entirely - a peer
message that never arrives, a spilled result that cannot be fetched.
"""
from __future__ import annotations

from pathlib import Path

from forge import mcp, peers, spill
from forge.tools import files, memory, web
from forge.tools import shell as shelltool
from forge.tools.base import ToolRegistry


def build_registry(workspace: Path, *, allow_hosts: list[str] | None = None,
                   allow_private_http: bool = False,
                   shell_allowlist: set[str] | None = None,
                   shell: bool = False,
                   allow_overwrite: bool = False,
                   mcp_tools: bool = True) -> ToolRegistry:
    reg = ToolRegistry()
    for tool in files.build(workspace, allow_overwrite=allow_overwrite):
        reg.register(tool)
    reg.register(shelltool.RunCommand(allowlist=shell_allowlist, shell=shell))
    reg.register(web.HttpRequest(allow_hosts=allow_hosts,
                                 allow_private=allow_private_http))
    reg.register(spill.FetchStoredResult())
    reg.register(peers.PeerSend())
    reg.register(memory.Remember())
    if mcp_tools:
        for tool in mcp.tools_from_config():
            reg.register(tool)
    from . import browser, procs
    for tool in (procs.ProcessStart(), procs.ProcessOutput(),
                 procs.ProcessStop()):
        reg.register(tool)
    manager = browser._BrowserManager()
    for tool in (browser.BrowserOpen(manager), browser.BrowserShot(manager),
                 browser.BrowserClick(manager), browser.BrowserFill(manager),
                 browser.BrowserClose(manager)):
        reg.register(tool)
    return reg