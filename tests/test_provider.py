"""The provider as Hermes drives it: lifecycle, setup, tools and recall. No network."""

import json

import httpx
import pytest

import cortexlayer_hermes_plugin as plugin
from agent import secret_scope
from agent.memory_manager import MemoryManager
from cortexlayer import CortexClient
from fake_server import FakeServer


class Provider(plugin.CortexLayerProvider):
    def __init__(self, server):
        super().__init__()
        self.server = server

    def _build_client(self, *, timeout, max_retries):
        return CortexClient(api_key="test-key", max_retries=0, http_client=httpx.Client(
            transport=httpx.MockTransport(self.server.handle)))


@pytest.fixture
def server():
    return FakeServer()


@pytest.fixture
def provider(server, tmp_path):
    made = Provider(server)
    made.initialize("session-1", hermes_home=str(tmp_path), platform="cli", user_id="alice")
    yield made
    made.shutdown()


def call(provider, tool, **args):
    answer = provider.handle_tool_call(tool, args)
    assert isinstance(answer, str)  # Hermes passes it on as it is
    return json.loads(answer)


# --- lifecycle and setup ---------------------------------------------------


def test_available_only_with_a_key(monkeypatch):
    monkeypatch.delenv("CORTEX_API_KEY", raising=False)
    assert not plugin.CortexLayerProvider().is_available()
    assert "API key" in plugin.CortexLayerProvider().unavailable_reason()
    monkeypatch.setenv("CORTEX_API_KEY", "ctx_test")
    assert plugin.CortexLayerProvider().is_available()
    assert plugin.CortexLayerProvider().unavailable_reason() == ""


def test_the_key_is_the_one_of_the_agent_being_served(monkeypatch, tmp_path):
    monkeypatch.setenv("CORTEX_API_KEY", "ctx_shared")
    monkeypatch.setattr(secret_scope, "scope", {"CORTEX_API_KEY": "ctx_mine"})
    provider = plugin.CortexLayerProvider()
    provider.initialize("session-1", hermes_home=str(tmp_path))
    for client in (provider._client, provider._recall_client):
        assert client._headers()["Authorization"] == "Bearer ctx_mine"
    provider.shutdown()


def test_another_agents_key_is_never_used(monkeypatch, tmp_path):
    monkeypatch.setenv("CORTEX_API_KEY", "ctx_shared")
    monkeypatch.setattr(secret_scope, "scope", {})
    provider = plugin.CortexLayerProvider()
    assert not provider.is_available()
    provider.initialize("session-1", hermes_home=str(tmp_path))
    assert "error" in call(provider, "library_list")
    provider.shutdown()


def test_initialize_requires_hermes_home(server):
    with pytest.raises(plugin.CortexProviderError):
        Provider(server).initialize("session-1")


@pytest.mark.parametrize("kwargs", [
    {"agent_context": "cron"}, {"agent_context": "flush"}, {"platform": "cron"}])
def test_scheduled_runs_do_nothing(server, tmp_path, kwargs):
    Provider(server).save_config({"session_library": "Notes"}, str(tmp_path))
    provider = Provider(server)
    provider.initialize("session-1", hermes_home=str(tmp_path), **kwargs)
    server.requests.clear()
    assert provider.prefetch("anything at all") == ""
    assert provider.on_pre_compress([{"role": "user", "content": "Remember the budget"}]) == ""
    assert "error" in call(provider, "library_list")
    assert provider.pre_compress_checkpoint_api_version == 1
    provider.shutdown()
    assert server.requests == []


def test_setup_says_that_no_chat_is_saved_until_a_library_is_chosen(server, tmp_path, capsys):
    fields = {f["key"]: f for f in Provider(server).get_config_schema()}
    assert fields["api_key"]["secret"] and fields["api_key"]["env_var"] == "CORTEX_API_KEY"
    assert "no chat is saved" in fields["session_library"]["description"]
    Provider(server).save_config({"session_library": "none"}, str(tmp_path))
    assert "no chat will be saved" in capsys.readouterr().out


def test_setup_reports_a_library_that_does_not_exist(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("CORTEX_API_KEY", "ctx_test")
    Provider(server).save_config({"session_library": "Nope"}, str(tmp_path))
    assert "no library called 'Nope' (libraries: Notes, Team/Plans)" in capsys.readouterr().out
    Provider(server).save_config({"session_library": "team/plans"}, str(tmp_path))
    assert "Could not" not in capsys.readouterr().out


# --- tools -----------------------------------------------------------------


def test_write_read_edit_and_search(provider, server):
    made = call(provider, "library_write", library="Notes", path="work/plan.md",
                content="# Plan\n\n## Budget\n\n100\n", summary="The plan for spring")
    assert made == {"path": "work/plan.md", "version": 1, "merged": False}
    assert "summary: The plan for spring" in server.text("work/plan.md")

    call(provider, "library_edit_section", library="notes", path="work/plan.md",
         heading="Budget", body="\n200\n")
    read = call(provider, "library_read", library="Notes", path="work/plan.md")
    assert "200" in read["content"] and "100" not in read["content"] and read["version"] == 2
    assert call(provider, "library_read", library="Notes", path="work/plan.md",
                lines="1-2")["content"] == "---\nsummary: The plan for spring"

    hit, = call(provider, "library_search", query="budget")["results"]
    assert (hit["library"], hit["path"]) == ("Notes", "work/plan.md")


def test_list_libraries_then_files(provider, server):
    server.add("lib-2", "a/one.md", "1")
    server.add("lib-2", "ab.md", "2")
    assert call(provider, "library_list")["libraries"] == [
        {"id": "lib-1", "name": "Notes"}, {"id": "lib-2", "name": "Team/Plans"}]
    files = call(provider, "library_list", library="Team/Plans", path_prefix="a")["files"]
    assert [f["path"] for f in files] == ["a/one.md"]


def test_write_does_not_replace_an_unread_file(provider, server):
    server.add("lib-1", "plan.md", "theirs")
    assert "version 1" in call(provider, "library_write", library="Notes", path="plan.md",
                               content="mine")["error"]
    assert server.text("plan.md") == "theirs"
    assert call(provider, "library_write", library="Notes", path="plan.md", content="mine",
                base_version=1)["version"] == 2


def test_write_says_when_the_text_was_kept_as_a_copy(provider, server):
    server.add("lib-1", "plan.md", "theirs")["version"] = 3
    answer = call(provider, "library_write", library="Notes", path="plan.md", content="mine",
                  base_version=2)
    assert "plan.md (conflict)" in answer["conflict"]


def test_a_shared_library_needs_its_hive_mind_in_the_name(provider):
    assert "Team/Plans" in call(provider, "library_list", library="Plans")["error"]


def test_libraries_with_the_same_name_need_an_id(provider, server):
    server.libraries.append({"id": "lib-3", "name": "notes", "project_id": None})
    assert "use an id" in call(provider, "library_list", library="Notes")["error"]
    assert call(provider, "library_list", library="lib-3") == {"files": []}


@pytest.mark.parametrize("tool, args", [
    ("library_read", {"library": "Notes"}), ("library_search", {"query": 5}),
    ("library_search", {"query": "x", "limit": "many"}),
    ("library_list", {"library": 7})])
def test_wrong_arguments_are_an_answer_not_a_crash(provider, tool, args):
    assert call(provider, tool, **args)["error"]


def test_unknown_tool_raises(provider):
    with pytest.raises(plugin.CortexProviderError):
        provider.handle_tool_call("memory_add", {})


# --- recall ----------------------------------------------------------------


def test_recall_adds_sections_with_their_place(provider, server):
    server.add("lib-2", "trip.md", "Dana moved to Lisbon.")
    text = provider.prefetch("Where did Dana move?")
    assert "[Team/Plans: trip.md > Top (lines 1-3)]\nDana moved to Lisbon." in text
    assert provider.recall_status().count == 1


def test_recall_stays_within_its_size(provider, server):
    server.snippet_chars = 5000
    for n in range(5):
        server.add("lib-1", f"{n}.md", "x" * 1200)
    text = provider.prefetch("anything at all")
    assert len(text) <= 3000
    assert provider.recall_status().count == text.count("x" * 1200) == 2


def test_recall_shortens_a_long_message_and_skips_small_talk(provider, server):
    provider.prefetch("word " * 2000)
    assert len(server.searches[0]["q"]) <= 1000
    assert provider.prefetch("thanks") == ""
    assert len(server.searches) == 1


def test_recall_forgets_the_last_count(provider, server):
    server.add("lib-1", "a.md", "text")
    provider.prefetch("a question")
    server.down = True
    assert provider.prefetch("another question") == ""
    assert provider.recall_status() is None


def test_hermes_still_works_when_cortexlayer_is_down(server, tmp_path, monkeypatch):
    monkeypatch.setenv("CORTEX_API_KEY", "ctx_test")
    server.down = True
    provider = Provider(server)
    provider.save_config({"session_library": "Notes"}, str(tmp_path))
    manager = MemoryManager()
    manager.add_provider(provider)
    manager.initialize_all(session_id="s", platform="cli", hermes_home=str(tmp_path))
    assert provider.prefetch("a question") == ""
    assert "error" in json.loads(manager.handle_tool_call("library_search", {"query": "x"}))
    assert "could not be saved" in manager.on_pre_compress(
        [{"role": "user", "content": "Remember the budget"}])
    manager.sync_all("a question", "an answer")
    manager.on_session_end([])
    manager.shutdown_all()


def test_turns_are_not_saved_and_no_memory_endpoint_is_called(provider, server):
    provider.prefetch("a question")
    provider.sync_turn("a question", "an answer")
    provider.on_session_end([{"role": "user", "content": "a question"}])
    for schema in provider.get_tool_schemas():
        call(provider, schema["name"], library="Notes", path="a.md", query="q", content="c",
             heading="h", body="b")
    assert [f["path"] for f in server.files.values()] == ["a.md"]  # written by the tool
    allowed = ("/v1/libraries", "/v1/files", "/v1/orgs")
    assert all(r.split(" ")[1].startswith(allowed) for r in server.requests)
