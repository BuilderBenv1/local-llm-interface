"""Assembling the tool set for a run."""
from __future__ import annotations

from pathlib import Path

from forge import peers, spill
from forge.tools import files, shell, web
from forge.tools.base import ToolRegistry


def build_registry(workspace: Path, *, allow_hosts: list[str] | None = None,
                   allow_private_http: bool = False,
                   shell_allowlist: set[str] | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    for tool in files.build(workspace):
        reg.register(tool)
    reg.register(shell.RunCommand(allowlist=shell_allowlist))
    reg.register(web.HttpRequest(allow_hosts=allow_hosts,
                                 allow_private=allow_private_http))
    reg.register(spill.FetchStoredResult())
    reg.register(peers.PeerSend())
    return reg
