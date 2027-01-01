"""Notes written before Hermes shortens a chat."""

import httpx
import pytest

import cortexlayer_hermes_plugin as plugin
from agent.memory_manager import MemoryManager
from cortexlayer.errors import CortexError
from fake_server import FakeServer
from test_provider import Provider

CHAT = [
    {"role": "user", "content": "The budget is 200."},
    {"role": "assistant", "content": "# Noted\n\nI will use 200."},
]


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def start(server, tmp_path):
    """Starts Hermes again on the same computer, with a library chosen."""
    Provider(server).save_config({"session_library": "Notes"}, str(tmp_path))

    def run(session="session-1"):
        provider = Provider(server)
        provider.initialize(session, hermes_home=str(tmp_path))
        return provider
    return run


def notes(server):
    return [f for f in server.files.values() if f["path"].startswith("Session notes/")]


def test_a_long_chat_goes_into_a_dated_note(start, server):
    said = start().on_pre_compress(CHAT)
    note, = notes(server)
    assert note["library"] == "lib-1" and note["path"] in said
    assert note["path"][len("Session notes/"):][:4].isdigit() and note["path"].endswith(".md")
    assert "**User**\n\n> The budget is 200." in note["content"]
    assert "**Hermes**\n\n> # Noted\n>\n> I will use 200." in note["content"]
    assert note["content"].startswith("---\nsummary: ")


def test_only_what_was_said_is_kept(start, server):
    start().on_pre_compress([
        {"role": "tool", "content": "raw output"}, {"role": "system", "content": "prompt"},
        {"role": "user", "content": "ok"}, {"role": "user", "content": None}, "junk",
        {"role": "user", "content": [{"type": "text", "text": "Look at this"},
                                     {"type": "image_url", "image_url": {"url": "data:x"}}]},
        {"role": "user", "content": "log " * 3000}])
    text = notes(server)[0]["content"]
    assert text.count("**User**") == 2 and "> Look at this" in text
    assert "raw output" not in text and "prompt" not in text and "data:x" not in text
    assert "[shortened]" in text and len(text) < 5000


def test_the_same_message_is_never_saved_twice(start, server):
    provider = start()
    provider.on_pre_compress(CHAT)
    assert provider.on_pre_compress(CHAT) == ""
    assert start().on_pre_compress(CHAT) == ""  # Hermes was restarted
    provider.on_pre_compress([*CHAT, {"role": "user", "content": "Make it 300."}])
    text = notes(server)[0]["content"]
    assert text.count("The budget is 200.") == 1 and text.count("Make it 300.") == 1


def test_a_save_whose_answer_was_lost_is_not_repeated(start, server):
    provider = start()
    server.lose_next_answer = True
    assert "could not be saved" in provider.on_pre_compress(CHAT)
    # "The budget" starts a message that was saved, but is not that message.
    provider.on_pre_compress([*CHAT, {"role": "user", "content": "The budget"}])
    note, = notes(server)
    assert note["content"].count("> The budget is 200.\n") == 1
    assert note["content"].count("> The budget\n") == 1


def test_a_failed_save_is_tried_again(start, server):
    provider = start()
    server.fail = httpx.Response(503, json={"error": "unavailable"})
    provider.on_pre_compress(CHAT)
    server.fail = None
    provider.on_pre_compress(CHAT)
    assert "The budget is 200." in notes(server)[0]["content"]


def test_a_shortened_chat_keeps_its_note_and_a_new_chat_gets_its_own(start, server):
    provider = start()
    provider.on_pre_compress(CHAT)
    provider.on_session_switch("session-2", parent_session_id="session-1", reason="compression")
    provider.on_pre_compress([{"role": "user", "content": "Still the same chat."}])
    assert len(notes(server)) == 1
    provider.on_session_switch("session-3", reset=True, reason="new_session")
    provider.on_pre_compress([{"role": "user", "content": "Another chat."}])
    assert len(notes(server)) == 2


def test_without_a_library_nothing_is_saved(server, tmp_path):
    provider = Provider(server)
    provider.initialize("session-1", hermes_home=str(tmp_path))
    assert provider.on_pre_compress(CHAT) == ""
    assert server.requests == []


def test_strict_mode_is_never_told_a_lost_chat_was_saved(start, server, tmp_path):
    """Hermes can be set to shorten a chat only once it is saved."""
    manager = MemoryManager()
    manager.add_provider(start())
    server.down = True
    with pytest.raises(CortexError):
        manager.on_pre_compress(CHAT, require_checkpoint=True)
    server.down = False
    assert manager.on_pre_compress(CHAT, require_checkpoint=True)

    Provider(server).save_config({"session_library": "none"}, str(tmp_path))
    manager = MemoryManager()
    manager.add_provider(start())
    with pytest.raises(RuntimeError):
        manager.on_pre_compress(CHAT, require_checkpoint=True)


def test_a_damaged_settings_file_does_not_stop_hermes(server, tmp_path):
    (tmp_path / "cortex").mkdir()
    (tmp_path / "cortex" / "config.json").write_text("[oops")
    provider = Provider(server)
    provider.initialize("session-1", hermes_home=str(tmp_path))
    assert provider.on_pre_compress(CHAT) == ""
    assert isinstance(provider, plugin.CortexLayerProvider)
