"""Tests for the online demo (Step 18): password, limits, source cards, service check."""

import threading
import tomllib
from types import SimpleNamespace

import pytest
import streamlit as st
from pinecone.errors import PineconeError
from streamlit.testing.v1 import AppTest

import src.chat
from scripts.cloud_secrets import qwen_toml, to_toml
from src import access, config, health
from src.chat import ChatService, best_part, source_cards
from src.graph.build import build_graph, open_checkpointer
from src.limits import DAY_LIMIT_TEXT, SLOW_DOWN_TEXT, UsageLimits
from src.providers.base import Health
from src.retrieval.sparse import load_kb_records
from tests.graph_fakes import World
from tests.test_chat import APP

PASSWORD = "correct-horse-battery"


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A computer without .env, as on Streamlit Cloud."""
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setitem(config.Secrets.model_config, "env_file", None)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    opened = []
    world = World(tmp_path)
    graph = build_graph(world.deps(), open_checkpointer(tmp_path / "c.db"))

    def open_service():
        opened.append(1)
        return ChatService(graph, limits=UsageLimits())

    monkeypatch.setattr(src.chat, "open_service", open_service)
    monkeypatch.setattr(config, "WRONG_PASSWORD_PAUSE_SECONDS", 0)
    st.cache_resource.clear()
    yield SimpleNamespace(world=world, opened=opened, root=tmp_path)
    st.cache_resource.clear()


# ---- password ---------------------------------------------------------------


@pytest.mark.parametrize("password", ["", "short"])
def test_a_server_without_a_good_password_is_closed(server, monkeypatch, password):
    monkeypatch.setenv("APP_PASSWORD", password)
    app = AppTest.from_file(APP).run()
    assert "not set up" in app.error[0].value
    assert len(app.chat_input) == 0 and not server.opened


def test_own_computer_needs_no_password(server):
    (server.root / ".env").write_text("", encoding="utf-8")
    assert access.access_mode() == "open"


def test_only_the_right_password_opens_the_chat(server, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", PASSWORD)
    app = AppTest.from_file(APP).run()
    for wrong in ("", "correct-horse", "пароль"):
        app.text_input[0].set_value(wrong)
        app.button[0].click().run()
        assert app.error[0].value == "Wrong password."
        assert len(app.chat_input) == 0 and not server.opened

    app.text_input[0].set_value(PASSWORD)
    app.button[0].click().run()
    app.chat_input[0].set_value("How do I fix VPN error 403?").run()
    assert not app.exception
    assert "Reconnect" in app.chat_message[1].markdown[0].value
    assert len(AppTest.from_file(APP).run().chat_input) == 0  # another visitor must sign in too


# ---- limits -----------------------------------------------------------------


@pytest.fixture
def clock():
    return SimpleNamespace(now=1_000_000.0)


@pytest.fixture
def limits(clock):
    return UsageLimits(lambda: clock.now)


def test_one_visitor_per_minute(limits, clock):
    results = [limits.take("a") for _ in range(config.QUESTIONS_PER_MINUTE + 1)]
    assert results[:-1] == [None] * config.QUESTIONS_PER_MINUTE
    assert results[-1] == SLOW_DOWN_TEXT
    assert limits.take("b") is None  # others go on
    clock.now += 60
    assert limits.take("a") is None


def test_a_new_name_for_every_question_does_not_help(limits):
    results = [limits.take(f"user-{i}") for i in range(config.QUESTIONS_PER_MINUTE_ALL + 5)]
    assert results.count(None) == config.QUESTIONS_PER_MINUTE_ALL


def test_questions_per_day(limits, clock, monkeypatch):
    monkeypatch.setattr(config, "QUESTIONS_PER_DAY", 3)
    assert [limits.take(str(i)) for i in range(4)] == [None, None, None, DAY_LIMIT_TEXT]
    clock.now += 86_400
    assert limits.take("a") is None


def test_money_per_day_and_one_warning(limits, caplog):
    limits.add_cost(config.USD_PER_DAY * 0.85)
    assert limits.take("a") is None
    limits.add_cost(config.USD_PER_DAY)
    assert limits.take("a") == DAY_LIMIT_TEXT
    assert limits.used_share() == 1.0
    assert len(caplog.records) == 1


def test_many_visitors_at_the_same_moment(limits):
    results = []
    threads = [
        threading.Thread(target=lambda i=i: results.append(limits.take(str(i)))) for i in range(60)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count(None) == config.QUESTIONS_PER_MINUTE_ALL


def test_over_the_limit_nothing_is_paid_but_a_draft_can_be_decided(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "QUESTIONS_PER_DAY", 1)
    world = World(tmp_path)
    world.intent = {"intent": "ticket"}
    graph = build_graph(world.deps(), open_checkpointer(tmp_path / "c.db"))
    service = ChatService(graph, limits=UsageLimits())
    draft = service.ask("t", "u", "Toner is empty, open a ticket")
    assert service.limits.usd == pytest.approx(draft.cost_usd) and draft.cost_usd > 0
    calls = len(world.calls)

    refused = service.ask("t2", "u", "Another question")
    assert (refused.content, refused.error, refused.cost_usd) == (DAY_LIMIT_TEXT, True, 0)
    assert len(world.calls) == calls
    assert "T-000001" in service.decide("t", "u", draft.idempotency_key, True).content


# ---- source cards -----------------------------------------------------------


def test_card_shows_the_part_about_the_question():
    [chunk] = [r for r in load_kb_records() if r.id == "KB-VPN-002#000"]
    section, excerpt = best_part(chunk.text, "How do I fix VPN error 403?")
    assert section.startswith("VPN-403")
    assert "not allowed to use the VPN" in excerpt
    assert len(excerpt) <= config.SOURCE_EXCERPT_CHARS + 4


def test_every_chunk_gives_a_card_text():
    for record in load_kb_records():
        assert best_part(record.text, "anything")[1]


def test_text_without_headings():
    assert best_part("Just text.", "q") == ("", "Just text.")


def test_only_cited_chunks_get_cards():
    chunks = [{"citation_id": c, "title": c, "text": f"# {c}\n\nbody {c}"} for c in "abc"]
    state = {"retrieved_chunks": chunks, "citation_ids": ["c", "a"], "query": "", "question": "q"}
    assert [(s.title, s.excerpt) for s in source_cards(state)] == [("c", "body c"), ("a", "body a")]


# ---- service check ----------------------------------------------------------


class FakeIndex:
    def __init__(self, found):
        self.found = found

    def fetch(self, **_):
        if isinstance(self.found, Exception):
            raise self.found
        return SimpleNamespace(vectors=self.found)


@pytest.mark.parametrize(
    "found, problem",
    [
        ({"id": 1}, ""),
        ({}, "the knowledge base is empty"),
        (PineconeError("secret text"), "PineconeError"),
    ],
)
def test_pinecone_check(monkeypatch, found, problem):
    monkeypatch.setattr(health, "open_client", lambda **_: None)
    monkeypatch.setattr(health, "open_index", lambda _: FakeIndex(found))
    result = health.check_pinecone()
    assert (result.ok, result.problem) == (not problem, problem)


def test_missing_qwen_is_shown_as_switched_off(monkeypatch):
    fake = SimpleNamespace(health=lambda: Health("deepseek", True, 0.1))
    monkeypatch.setattr(health, "check_pinecone", lambda: Health("pinecone", True, 0.1))
    monkeypatch.setattr(health, "open_providers", lambda: {"deepseek": fake})
    results = {r.provider: r for r in health.check_services()}
    assert results["deepseek"].ok and results["pinecone"].ok
    assert "switched off" in results["qwen"].problem


def test_text_for_the_secrets_field():
    keys = config.Secrets(
        _env_file=None, pinecone_api_key="p", deepseek_api_key='d"\\', vast_api_key="v"
    ).model_copy(update={"langsmith_tracing": True})
    values = tomllib.loads(to_toml(keys, PASSWORD))
    assert values["DEEPSEEK_API_KEY"] == 'd"\\' and values["APP_PASSWORD"] == PASSWORD
    assert values["LANGSMITH_TRACING"] == "true"  # a real true would be ignored by Streamlit
    assert "VAST_API_KEY" not in values


def test_two_lines_that_connect_the_site_to_qwen():
    lines = tomllib.loads(qwen_toml("https://a.trycloudflare.com/v1", "key"))
    assert lines == {"QWEN_BASE_URL": "https://a.trycloudflare.com/v1", "QWEN_API_KEY": "key"}


@pytest.mark.parametrize(("url", "key"), [("http://localhost:8080/v1", "k"), ("https://a/v1", "")])
def test_no_qwen_lines_that_cannot_work(url, key):
    with pytest.raises(ValueError):
        qwen_toml(url, key)
