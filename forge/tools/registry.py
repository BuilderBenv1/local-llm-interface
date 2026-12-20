"""Assembling the tool set for a run."""
from __future__ import annotations

from pathlib import Path

from forge import mcp, peers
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
    reg.register(memory.Remember())
    reg.register(peers.PeerSend())
    if mcp_tools:
        for tool in mcp.tools_from_config():
            reg.register(tool)
    return reg