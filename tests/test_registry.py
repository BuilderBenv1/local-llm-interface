"""The registry must offer every tool the rest of the system expects.

A missing registration fails nowhere near this file: peer messages stop
arriving, spilled results cannot be fetched, and nothing errors until a run
misbehaves two modules away. Asserting the set makes the omission local.
"""
from forge.tools.registry import build_registry

REQUIRED = {
    "read_file", "search", "write_file", "edit_file", "list_files",
    "run_command", "http_request", "remember", "fetch_stored_result",
    "peer_send",
}


def test_registry_offers_every_tool(tmp_path):
    names = set(build_registry(tmp_path, mcp_tools=False).names())
    assert REQUIRED <= names, f"missing from the registry: {REQUIRED - names}"