"""What is sent to LangSmith, checked on a fake connection: nothing leaves this computer."""

import json
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from src import config, tracing
from src.chat import ChatService
from src.graph.build import build_graph, open_checkpointer
from src.providers.base import ProviderError
from src.tracing import Tracing, clean, clean_text, open_client, open_tracing
from tests.graph_fakes import CID, FakeProvider, World


class FakeSession:
    """Instead of the internet: keeps every request body."""

    def __init__(self, broken: bool = False):
        self.headers = {}
        self.broken = broken
        self.sent = []

    def request(self, method, url, data=None, **kwargs):
        if self.broken:
            raise ConnectionError("LangSmith is down")
        self.sent.append((url, json.loads(data)))
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=dict, text="")

    def mount(self, *args):
        pass

    def close(self):
        pass

    def runs(self) -> dict[str, dict]:
        """name -> run. A run is sent twice, at its start and end: put both together."""
        found: dict[str, dict] = {}
        for url, body in self.sent:
            run = found.setdefault(body.get("id") or url.split("/")[-1], {})
            run.update({name: value for name, value in body.items() if value is not None})
        return {run["name"]: run for run in found.values()}


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@pytest.fixture
def session():
    return FakeSession()


def make_service(world, session, tmp_path, background=False, **changes) -> ChatService:
    """background=True: as in the app, a separate thread sends the traces."""
    client = open_client("key", session=session, auto_batch_tracing=background, info={})
    graph = build_graph(world.deps(**changes), open_checkpointer(tmp_path / "c.db"))
    return ChatService(graph, Tracing(client, "project"))


def test_one_question_is_one_trace_with_all_facts(world, session, tmp_path):
    make_service(world, session, tmp_path).ask("chat-1", "user-9", "How do I fix VPN-403?")
    runs = session.runs()
    top = runs["question"]
    assert len({run["trace_id"] for run in runs.values()}) == 1
    assert {"classify", "retrieve", "router", "generate", "validate"} <= set(runs)

    facts = top["extra"]["metadata"]
    assert facts["thread_id"] == "chat-1"
    assert (facts["provider"], facts["intent"]) == ("deepseek", "knowledge")
    assert "routine question" in facts["route_reason"]
    assert facts["retrieval_ids"] == [CID]
    assert (facts["search_mode"], facts["rerank_model"]) == ("reranked", config.RERANK_MODEL)
    assert facts["cost_usd_max"] == pytest.approx(0.00008)
    assert facts["commit"]
    assert top["outputs"]["citation_ids"] == [CID] and top["start_time"] < top["end_time"]

    answer = runs["answer: deepseek"]
    assert answer["run_type"] == "llm"
    usage = answer["extra"]["metadata"]["usage_metadata"]
    assert (usage["input_tokens"], usage["output_tokens"]) == (100, 10)
    assert usage["total_cost"] == pytest.approx(0.00004)
    assert runs["search"]["run_type"] == "retriever"
    assert runs["search"]["outputs"]["hits"] == [{"rank": 1, "citation_id": CID, "score": 0.9}]


def test_personal_data_is_hidden(world, session, tmp_path):
    world.scores = [0.9, 0.9]
    service = make_service(world, session, tmp_path)
    service.ask("t", "user-9", "Mail to anna@corp.example or +7 912 345 67 89, PC 10.20.30.40")
    service.ask("t", "user-9", "And now?")  # the chat memory goes into the prompt
    sent = json.dumps(session.sent)
    assert "[email]" in sent and "[phone]" in sent and "[ip]" in sent
    for private in ("anna@", "912 345", "10.20.30", "user-9"):
        assert private not in sent


def test_message_with_a_secret_has_no_trace(world, session, tmp_path):
    make_service(world, session, tmp_path).ask("t", "u", "My password is Winter2026!")
    assert session.sent == []


def test_secret_in_ticket_details_is_not_sent(world, session, tmp_path):
    world.intent = {"intent": "ticket"}
    service = make_service(world, session, tmp_path)
    draft = service.ask("t", "u", "Open a ticket")
    service.decide("t", "u", draft.idempotency_key, True, details="password is Winter2026!")
    sent = json.dumps(session.sent)
    assert "Winter2026" not in sent
    facts = session.runs()["ticket decision"]["extra"]["metadata"]
    assert facts["approval_state"] == "approved"


def test_failed_model_and_fallback_are_visible(world, session, tmp_path, monkeypatch):
    monkeypatch.setitem(config.ROUTES, "routine", ("qwen", "deepseek"))

    def dead(messages):
        raise ProviderError("qwen", "timeout")

    providers = {"qwen": FakeProvider(dead), "deepseek": FakeProvider(world.llm)}
    make_service(world, session, tmp_path, providers=providers).ask("t", "u", "VPN-403")
    runs = session.runs()
    assert runs["answer: qwen"]["error"] == "timeout"
    assert "error" not in runs["answer: deepseek"]
    assert runs["answer: deepseek"]["extra"]["metadata"]["fallback"] is True
    assert runs["question"]["extra"]["metadata"]["fallback"] is True


def test_failed_question_is_marked_red(world, session, tmp_path):
    world.answer = ProviderError("deepseek", "timeout")
    reply = make_service(world, session, tmp_path).ask("t", "u", "VPN-403")
    assert reply.error
    assert "did not answer in time" in session.runs()["question"]["error"]


def test_chat_works_if_langsmith_is_down(world, tmp_path):
    service = make_service(world, FakeSession(broken=True), tmp_path, background=True)
    assert CID in service.ask("t", "u", "VPN-403").citations


def test_nothing_is_sent_when_switched_off(world, tmp_path, monkeypatch):
    """Also if the computer itself has LANGSMITH_TRACING=true: that would skip the cleaning."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "key")
    seen = []
    monkeypatch.setattr("langsmith.Client.create_run", lambda *a, **kw: seen.append(kw))
    service = ChatService(build_graph(world.deps(), open_checkpointer(tmp_path / "c.db")))
    assert service.ask("t", "u", "VPN-403").citations == [CID]
    assert seen == []


@pytest.mark.parametrize(
    "on, key, enabled", [(True, "k", True), (False, "k", False), (True, "", False)]
)
def test_needs_both_the_switch_and_the_key(monkeypatch, on, key, enabled):
    secrets = config.Secrets(_env_file=None, langsmith_tracing=on, langsmith_api_key=key)
    monkeypatch.setattr(config, "get_secrets", lambda: secrets)
    monkeypatch.setattr(tracing, "open_client", lambda key: "client")
    assert (open_tracing().client is not None) == enabled


def test_our_own_keys_are_hidden(monkeypatch):
    secrets = config.Secrets(_env_file=None, qwen_api_key=SecretStr("very-own-key"))
    monkeypatch.setattr(config, "get_secrets", lambda: secrets)
    tracing.our_keys.cache_clear()
    try:
        assert clean({"error": "401 for very-own-key"}) == {"error": "401 for [hidden]"}
    finally:
        tracing.our_keys.cache_clear()


@pytest.mark.parametrize(
    "text",
    ["VPN-403", "T-000001", "KB-VPN-002#000", "2026-12-27T09:00:00+00:00", "27.12.2026", "10 GB",
     "version 2.4.1", "PRN-2F-01", "$0.00008"],
)  # fmt: skip
def test_useful_facts_stay(text):
    assert clean_text(text) == text
