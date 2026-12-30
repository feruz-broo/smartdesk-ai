"""The summary of a long chat, with fakes: free, no network."""

import pytest

from src import config
from src.graph.prompts import check_summary, format_chat, summary_messages
from src.providers.base import ProviderError
from tests.graph_fakes import World
from tests.test_graph import make_service, state_of


def said(role, text):
    return {"role": role, "content": text}


@pytest.fixture
def world(tmp_path):
    world = World(tmp_path)
    world.scores = [0.9] * 40
    return world


def talk(service, questions, thread="t1"):
    for number in range(1, questions + 1):
        service.ask(thread, "ann", f"Question {number} about VPN-{400 + number}")


def test_short_chat_has_no_summary(world, tmp_path):
    service = make_service(world, tmp_path)
    talk(service, 6)
    assert "summary" not in world.calls
    assert "Question 1 " in world.prompts[-2]  # the intent call still sees everything


def test_long_chat_gets_a_summary_every_third_question(world, tmp_path):
    service = make_service(world, tmp_path)
    talk(service, 7)
    assert world.calls.count("summary") == 1
    state = state_of(service)
    assert state["summarized"] == 6 and len(state["messages"]) == 14  # the full text stays saved
    intent = world.prompts[-2]
    assert intent.startswith("Summary of the messages before them:\nUser: VPN fails.")
    assert "Question 3 " not in intent.partition("Earlier messages:")[2]
    assert "Question 4 " in intent and "Question 7 " in intent  # nothing is lost between them
    talk(service, 2)
    assert world.calls.count("summary") == 1
    talk(service, 1)
    assert world.calls.count("summary") == 2 and state_of(service)["summarized"] == 12


def test_codes_survive_even_if_the_model_forgets_them(world, tmp_path):
    service = make_service(world, tmp_path)
    talk(service, 7)
    assert "VPN-401" in state_of(service)["summary"] and "VPN-403" in state_of(service)["summary"]


def test_ticket_draft_sees_the_summary(world, tmp_path):
    service = make_service(world, tmp_path)
    talk(service, 7)
    world.intent = {"intent": "ticket"}
    service.ask("t1", "ann", "Open a ticket about my first problem")
    assert world.calls[-1] == "draft" and "VPN-401" in world.prompts[-1]


@pytest.mark.parametrize("bad", ["", "User: VPN-999 fails.", ProviderError("deepseek", "timeout")])
def test_bad_summary_changes_nothing(world, tmp_path, bad):
    service = make_service(world, tmp_path)
    world.summary = bad
    talk(service, 7)
    state = state_of(service)
    assert state.get("summary", "") == "" and state.get("summarized", 0) == 0
    if isinstance(bad, str):  # after an error the same model may be tried or not, see the router
        assert state["error"] is None and state["answer"].startswith("Reconnect")


def test_every_chat_has_its_own_summary(world, tmp_path):
    service = make_service(world, tmp_path)
    talk(service, 7)
    service.ask("t2", "bob", "Hello, my mail is slow")
    assert "Summary" not in world.prompts[-2]
    assert "summary" not in state_of(service, "t2")


def test_check_summary():
    old = [said("user", "MAIL-552 again"), said("assistant", "T-000007 is saved, see KB-VPN-002")]
    assert check_summary("User: mail is full", "", old) == (
        "User: mail is full\nAlso mentioned: MAIL-552, T-000007"
    )
    assert "WIFI-101" in check_summary("User: mail", "User: WIFI-101", old)  # from before
    long = check_summary("word " * 1000, "", [said("user", "hi")])
    assert len(long) <= config.SUMMARY_MAX_CHARS + 4


def test_user_words_are_not_cut_before_the_summary():
    text = "a" * 400 + " important middle " + "b" * 400
    prompt = summary_messages("", [said("user", text), said("assistant", text)])[1]["content"]
    assert prompt.count("important middle") == 1


def test_prompt_of_a_short_chat_is_the_same_as_before():
    [message] = format_chat([said("user", "a")], "b")
    assert message["content"] == "Earlier messages:\nuser: a\n\nNew message:\nb"
