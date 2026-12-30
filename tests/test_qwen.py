"""Qwen before renting a GPU: everything runs against a fake llama-server. Free."""

import socket

import pytest

from src import config
from src.chat import ChatService
from src.graph.build import build_graph, open_checkpointer
from src.providers import open_providers
from src.providers.base import InvokeOptions, ProviderError
from src.providers.qwen import QwenProvider, is_safe_url
from tests.fake_llama_server import FakeLlamaServer
from tests.graph_fakes import CID, FakeProvider, World


@pytest.fixture
def server():
    return FakeLlamaServer()


def test_answer_and_request(server):
    server.answers = [" Reconnect. "]
    result = QwenProvider(server.client()).invoke([{"role": "user", "content": "hi"}])
    assert (result.text, result.model) == ("Reconnect.", "qwen4-35b-a3b")
    [sent] = server.requests
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}  # else the text is empty
    assert (sent["temperature"], sent["max_tokens"]) == (0.0, config.QWEN_MAX_TOKENS)


def test_json_mode_and_other_options(server):
    options = InvokeOptions(temperature=0.7, max_tokens=5, json_mode=True)
    QwenProvider(server.client()).invoke([], options)
    [sent] = server.requests
    assert sent["response_format"] == {"type": "json_object"}
    assert (sent["temperature"], sent["max_tokens"]) == (0.7, 5)


def test_price_is_the_time_on_the_gpu(server):
    provider = QwenProvider(server.client())
    usage = provider.invoke([]).usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.cache_hit_tokens) == (900, 50, 400)
    assert 0 < usage.cost_usd < 0.001
    hour = provider.read_usage(None, seconds=3600)
    assert hour.cost_usd == pytest.approx(config.QWEN_GPU_USD_PER_HOUR)


@pytest.mark.parametrize(
    ("state", "kind"), [("down", "unavailable"), ("loading", "unavailable"), ("slow", "timeout")]
)
def test_server_problems(server, state, kind):
    server.state = state
    provider = QwenProvider(server.client())
    with pytest.raises(ProviderError) as caught:
        provider.invoke([])
    assert caught.value.kind == kind
    health = provider.health()
    assert not health.ok and kind in health.problem


def test_wrong_key_is_seen_by_health(server):
    health = QwenProvider(server.client(key="wrong")).health()
    assert not health.ok and "auth" in health.problem and "wrong key" not in health.problem


def test_health_of_a_ready_server_and_of_another_model(server):
    provider = QwenProvider(server.client())
    assert provider.health().ok and server.requests == []  # no tokens
    server.model = "something-else"
    assert "not offered" in provider.health().problem


@pytest.mark.parametrize(
    ("url", "key", "problem"),
    [
        ("", "k", "QWEN_BASE_URL is empty"),
        ("http://1.2.3.4:8080/v1", "k", "must start with https"),
        ("https://qwen.test/v1", "", "QWEN_API_KEY is empty"),
    ],
)
def test_missing_or_unsafe_settings(monkeypatch, url, key, problem):
    secrets = config.Secrets(_env_file=None, qwen_base_url=url, qwen_api_key=key)
    monkeypatch.setattr(config, "get_secrets", lambda: secrets)
    assert problem in QwenProvider().health().problem


def test_safe_urls():
    assert is_safe_url("https://qwen.test/v1") and is_safe_url("http://localhost:8080/v1")
    assert not is_safe_url("http://localhost.evil.test/v1") and not is_safe_url("qwen.test")


@pytest.mark.parametrize(
    ("url", "names"),
    [("", ["deepseek"]), ("https://qwen.test/v1", ["deepseek", "qwen"])],
)
def test_qwen_joins_only_with_an_address(monkeypatch, url, names):
    secrets = config.Secrets(_env_file=None, qwen_base_url=url)
    monkeypatch.setattr(config, "get_secrets", lambda: secrets)
    assert sorted(open_providers()) == names


# ---- the whole graph with Qwen first and DeepSeek as the reserve ----


@pytest.fixture
def two_providers(server, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROUTES", dict.fromkeys(config.ROUTES, ("qwen", "deepseek")))
    world = World(tmp_path)  # plays DeepSeek and the search
    providers = {"qwen": QwenProvider(server.client()), "deepseek": FakeProvider(world.llm)}
    graph = build_graph(world.deps(providers=providers), open_checkpointer(tmp_path / "c.db"))
    return world, ChatService(graph)


def test_graph_answers_with_qwen(server, two_providers):
    world, service = two_providers
    server.answers = ['{"intent": "knowledge"}', f"Reconnect [{CID}]."]
    reply = service.ask("t", "u", "VPN-403")
    assert reply.citations == [CID] and world.calls == []  # DeepSeek was not asked


def test_qwen_stops_before_the_answer_and_deepseek_takes_over(server, two_providers):
    _, service = two_providers
    server.answers = ['{"intent": "knowledge"}']
    chat = server.chat

    def answer_once_then_die(body):
        server.state = "down"
        return chat(body)

    server.chat = answer_once_then_die
    reply = service.ask("t", "u", "VPN-403")
    assert not reply.error and reply.citations == [CID]
    assert "deepseek (fallback: qwen failed (unavailable))" in reply.details  # shown in Details


@pytest.mark.parametrize("state", ["down", "loading", "slow"])
def test_qwen_is_not_available_from_the_start(server, two_providers, state):
    _, service = two_providers
    server.state = state
    reply = service.ask("t", "u", "VPN-403")
    assert not reply.error and reply.citations == [CID]
    assert reply.details.count("qwen: ") == 1  # asked once, not again for the answer


# ---- the guard itself ----


def test_no_test_can_reach_the_internet():
    with pytest.raises(pytest.fail.Exception, match="internet"):
        socket.create_connection(("example.com", 443), timeout=1)


def test_answer_in_pieces_gives_the_same_result(server):
    server.answers = ["Reconnect to the VPN."]
    parts = []
    streamed = QwenProvider(server.client()).invoke([], on_text=parts.append)
    whole = QwenProvider(server.client()).invoke([])
    assert streamed.text == whole.text == parts[-1]
    assert parts[0] == "Recon" and len(parts) == 5
    assert (streamed.usage.prompt_tokens, streamed.usage.cache_hit_tokens) == (900, 400)
    assert server.requests[0]["stream_options"] == {"include_usage": True}
    assert "stream" not in server.requests[1]
