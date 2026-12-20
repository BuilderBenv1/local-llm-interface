"""Which entry point a command line reaches.

This is pinned because the failure is invisible: arguments used to be dropped,
so a run looked like a hang on a server banner.
"""
import sys

import forge.__main__ as entry


def test_subcommand_reaches_the_cli(monkeypatch):
    seen = {}
    monkeypatch.setattr("forge.cli.main", lambda argv: seen.update(argv=argv) or 0)
    monkeypatch.setattr(sys, "argv", ["forge", "run", "build-tool"])
    assert entry.main() == 0
    assert seen["argv"] == ["run", "build-tool"]


def test_unknown_word_reaches_the_cli(monkeypatch):
    seen = {}
    monkeypatch.setattr("forge.cli.main", lambda argv: seen.update(argv=argv) or 1)
    monkeypatch.setattr(sys, "argv", ["forge", "rn", "build-tool"])
    assert entry.main() == 1
    assert seen["argv"] == ["rn", "build-tool"]


def test_no_arguments_serves_the_ui(monkeypatch):
    started = {}
    monkeypatch.setattr(sys, "argv", ["forge", "--no-browser"])
    monkeypatch.setattr(entry, "create_app", lambda: object())
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: started.update(kw))
    assert entry.main() == 0
    assert "port" in started


def test_port_flag_still_serves(monkeypatch):
    started = {}
    monkeypatch.setattr(sys, "argv", ["forge", "--port", "8790", "--no-browser"])
    monkeypatch.setattr(entry, "create_app", lambda: object())
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: started.update(kw))
    assert entry.main() == 0
    assert started["port"] >= 8790