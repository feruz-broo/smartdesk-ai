"""Tests for the Streamlit app with a fake graph world. No real Pinecone or DeepSeek calls."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.chat
from src import access
from src.chat import ChatMessage, ChatService, count_questions, total_cost
from src.graph.build import build_graph, open_checkpointer
from src.limits import UsageLimits
from tests.graph_fakes import CID, DRAFT, World

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_totals():
    messages = [
        ChatMessage(role="user", content="a"),
        ChatMessage(role="assistant", content="b", cost_usd=0.001),
        ChatMessage(role="user", content="c"),
        ChatMessage(role="assistant", content="d", cost_usd=0.0005),
    ]
    assert count_questions(messages) == 2
    assert total_cost(messages) == pytest.approx(0.0015)


@pytest.fixture
def world(monkeypatch, tmp_path):
    world = World(tmp_path)
    graph = build_graph(world.deps(), open_checkpointer(tmp_path / "c.db"))
    monkeypatch.setattr(src.chat, "open_service", lambda: ChatService(graph, limits=UsageLimits()))
    monkeypatch.setattr(access, "access_mode", lambda: "open")
    st.cache_resource.clear()
    yield world
    st.cache_resource.clear()


def test_app_shows_question_answer_and_sources(world):
    app = AppTest.from_file(APP).run()
    assert not app.exception
    assert len(app.chat_message) == 0

    app.chat_input[0].set_value("  How do I fix VPN error 403?  ").run()
    assert world.queries == ["How do I fix VPN error 403?"]
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert "Reconnect" in app.chat_message[1].markdown[0].value
    card = app.chat_message[1].expander[0]
    assert CID in card.label and card.text[0].value == "Some text."
    assert "Questions in this chat: 1" in [c.value for c in app.sidebar.caption]


def test_thread_stays_on_rerun_and_new_chat_starts_another(world):
    world.scores = [0.9, 0.9]
    app = AppTest.from_file(APP).run()
    thread, user = app.session_state.thread_id, app.session_state.user_id
    app.chat_input[0].set_value("first").run()
    app.chat_input[0].set_value("second").run()
    assert len(app.chat_message) == 4
    assert app.session_state.thread_id == thread

    app.button(key="new_chat").click().run()
    assert len(app.chat_message) == 0
    assert app.session_state.thread_id != thread
    assert app.session_state.user_id == user

    assert AppTest.from_file(APP).run().session_state.user_id != user  # another visitor


@pytest.mark.parametrize("button, text", [("approve", "T-000001"), ("reject", "did not create")])
def test_ticket_buttons(world, button, text):
    world.intent = {"intent": "ticket"}
    app = AppTest.from_file(APP).run()
    app.chat_input[0].set_value("Toner is empty, open a ticket").run()
    assert app.chat_input[0].disabled
    assert any("Toner is empty" in t.value for t in app.chat_message[1].text)

    app.button(key=button).click().run()
    assert not app.exception
    assert text in app.chat_message[2].markdown[0].value
    assert not app.chat_input[0].disabled
    assert [b.key for b in app.button] == [
        "new_chat",
        "check_services",
    ]  # the decision cannot be made twice


def test_blank_question_is_ignored(world):
    app = AppTest.from_file(APP).run()
    app.chat_input[0].set_value("   ").run()
    assert world.calls == []
    assert len(app.chat_message) == 0


def test_missing_detail_can_be_typed_before_approve(world):
    world.intent = {"intent": "ticket"}
    world.draft = {**DRAFT, "question": "Which toner colour?"}
    app = AppTest.from_file(APP).run()
    app.chat_input[0].set_value("Toner is empty, open a ticket").run()
    assert "Which toner colour?" in app.text_input[0].label
    app.text_input[0].set_value("Black").run()
    app.button(key="approve").click().run()
    assert not app.exception and len(app.text_input) == 0
    app.chat_input[0].set_value("Show T-000001").run()
    assert "Which toner colour? Black" in app.chat_message[-1].markdown[0].value
