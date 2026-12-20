import pytest

from forge.chat import Chat, _build_messages, new_chat, pin, set_workspace


def test_first_ask_is_pinned_and_survives_compaction():
    c = new_chat()
    assert pin(c, "make the router log failures")
    assert "make the router log failures" in _build_messages(c, [], None)[0]["content"]


def test_pins_are_deduplicated_and_capped():
    c = new_chat()
    assert pin(c, "one")
    assert not pin(c, "one")
    for i in range(20):
        pin(c, f"fact {i}")
    assert len(c.pinned) == 12


def test_pins_are_outside_the_transcript():
    c = new_chat()
    pin(c, "goal")
    c.messages = []
    assert "goal" in _build_messages(c, [], None)[0]["content"]


def test_workspace_must_exist(tmp_path):
    c = new_chat()
    with pytest.raises(ValueError):
        set_workspace(c, str(tmp_path / "nope"))
    assert set_workspace(c, str(tmp_path)) == tmp_path.resolve()
    assert c.workspace == str(tmp_path.resolve())


def test_brief_is_injected_and_capped(tmp_path):
    (tmp_path / "FORGE.md").write_text("x" * 20_000, encoding="utf-8")
    system = _build_messages(new_chat(), [], tmp_path)[0]["content"]
    assert "Project notes" in system
    assert len(system) < 20_000