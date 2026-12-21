"""The chat endpoints, driven in-process. ASGITransport skips startup, so no
background sweep is launched, and chats are written to a temp folder."""
import asyncio

import httpx
import pytest

from forge import chat as chatmod
from forge.server.app import create_app


@pytest.fixture
def chats(tmp_path, monkeypatch):
    monkeypatch.setattr(chatmod, "CHATS", tmp_path / "chats")
    monkeypatch.setattr(chatmod, "ASK", tmp_path / "ask")
    chatmod.save(chatmod.Chat(id="w1"))
    return tmp_path


def patch(payload: dict) -> httpx.Response:
    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://forge") as client:
            return await client.patch("/api/chats/w1", json=payload)
    return asyncio.run(go())


def test_workspace_expands_home_and_stores_the_resolved_path(chats, monkeypatch):
    project = chats / "home" / "proj"
    project.mkdir(parents=True)
    # expanduser reads USERPROFILE on Windows and HOME elsewhere.
    monkeypatch.setenv("USERPROFILE", str(chats / "home"))
    monkeypatch.setenv("HOME", str(chats / "home"))

    resp = patch({"workspace": "~/proj"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["workspace"] == str(project.resolve())
    assert chatmod.load("w1").workspace == str(project.resolve())


@pytest.mark.parametrize("value", ["missing", "a-file", 7])
def test_workspace_must_be_an_existing_folder(chats, value):
    (chats / "a-file").write_text("x", encoding="utf-8")
    if isinstance(value, str):
        value = str(chats / value)

    resp = patch({"workspace": value, "title": "renamed"})
    assert resp.status_code == 400, resp.text
    # A rejected PATCH saves nothing, not even the fields that were valid.
    saved = chatmod.load("w1")
    assert saved.workspace == "" and saved.title == "New chat"


def test_empty_workspace_returns_the_chat_to_its_scratch_folder(chats):
    patch({"workspace": str(chats)})
    resp = patch({"workspace": ""})
    assert resp.status_code == 200, resp.text
    assert chatmod.load("w1").workspace == ""
