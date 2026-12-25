"""Tests for the Step 4 chat. No real Pinecone or DeepSeek calls."""

from pathlib import Path

import httpx
import openai
import pytest
from streamlit.testing.v1 import AppTest

import src.chat
from src.answer import Answer
from src.chat import ChatMessage, count_questions, reply_to, total_cost

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def make_answer(question: str) -> Answer:
    return Answer(
        question=question,
        text="Reconnect the VPN [KB-VPN-002#000].",
        found=True,
        citations=["KB-VPN-002#000"],
        invalid_citations=[],
        chunks_used=["KB-VPN-002#000"],
        model="deepseek-flash",
        cost_usd=0.0004,
    )


def test_reply_keeps_text_citations_and_cost():
    reply = reply_to("VPN 403?", ask=make_answer)
    assert reply.role == "assistant"
    assert reply.content == "Reconnect the VPN [KB-VPN-002#000]."
    assert reply.citations == ["KB-VPN-002#000"]
    assert reply.cost_usd == 0.0004
    assert reply.error is False


def test_runtime_error_becomes_a_message():
    def broken(question):
        raise RuntimeError("DEEPSEEK_API_KEY is empty: put it in .env")

    reply = reply_to("hi", ask=broken)
    assert reply.error is True
    assert "DEEPSEEK_API_KEY is empty" in reply.content


def test_provider_error_shows_only_the_type():
    def timeout(question):
        raise openai.APITimeoutError(request=httpx.Request("POST", "https://x.test"))

    reply = reply_to("hi", ask=timeout)
    assert reply.error is True
    assert "APITimeoutError" in reply.content
    assert "x.test" not in reply.content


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
def fake_reply(monkeypatch):
    asked = []

    def fake(question):
        asked.append(question)
        return reply_to(question, ask=make_answer)

    monkeypatch.setattr(src.chat, "reply_to", fake)
    return asked


def test_app_shows_question_answer_and_sources(fake_reply):
    app = AppTest.from_file(APP).run()
    assert not app.exception
    assert len(app.chat_message) == 0

    app.chat_input[0].set_value("  How do I fix VPN error 403?  ").run()
    assert fake_reply == ["How do I fix VPN error 403?"]
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert "Reconnect the VPN" in app.chat_message[1].markdown[0].value
    assert "KB-VPN-002#000" in app.chat_message[1].caption[0].value
    assert "Questions in this chat: 1" in [c.value for c in app.sidebar.caption]


def test_history_stays_and_new_chat_clears_it(fake_reply):
    app = AppTest.from_file(APP).run()
    app.chat_input[0].set_value("first").run()
    app.chat_input[0].set_value("second").run()
    assert len(app.chat_message) == 4  # earlier messages stay on screen

    app.sidebar.button[0].click().run()
    assert len(app.chat_message) == 0
    assert app.session_state.messages == []


def test_blank_question_is_ignored(fake_reply):
    app = AppTest.from_file(APP).run()
    app.chat_input[0].set_value("   ").run()
    assert fake_reply == []
    assert len(app.chat_message) == 0
