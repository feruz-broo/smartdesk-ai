"""Tests for the provider interface and DeepSeek, with fakes (no network, no cost)."""

import json
import socketserver
import threading
import time
from types import SimpleNamespace

import httpx
import openai
import pytest

from src import config
from src.providers import open_providers
from src.providers.base import InvokeOptions, ProviderError, Usage, normalize_error
from src.providers.deepseek import DeepSeekProvider

SECRET = "sk-secret and the user's question"
REQUEST = httpx.Request("POST", "https://api.test")


def status_error(code):
    response = httpx.Response(code, request=REQUEST)
    return openai.APIStatusError(SECRET, response=response, body=None)


class FakeOpenAI:
    """Stands in for openai.OpenAI: remembers the request, returns or raises what we prepared."""

    def __init__(self, content="Hi", usage=None, finish="stop", error=None, models=None):
        self.content, self.finish, self.error = content, finish, error
        self.usage = usage or SimpleNamespace(
            prompt_tokens=900, completion_tokens=50, prompt_cache_hit_tokens=400
        )
        self.model_ids = models or [config.DEEPSEEK_MODEL]
        self.kwargs, self.options = None, None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.models = SimpleNamespace(list=self.list_models)

    def with_options(self, **options):
        self.options = options
        return self

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        choice = SimpleNamespace(
            message=SimpleNamespace(content=self.content), finish_reason=self.finish
        )
        return SimpleNamespace(model="deepseek-flash", choices=[choice], usage=self.usage)

    def list_models(self):
        if self.error:
            raise self.error
        return SimpleNamespace(data=[SimpleNamespace(id=name) for name in self.model_ids])


def set_key(monkeypatch, key):
    secrets = config.Secrets(_env_file=None, deepseek_api_key=key)
    monkeypatch.setattr(config, "get_secrets", lambda: secrets)


class BusyDeepSeek(socketserver.BaseRequestHandler):
    """Says 200 at once, then only an empty line now and then, like the real one when it is busy."""

    def handle(self):
        self.request.recv(65536)
        head = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked"
        try:
            self.request.sendall(f"{head}\r\n\r\n".encode())
            for _ in range(40):
                self.request.sendall(b"1\r\n\n\r\n")
                time.sleep(0.1)
        except OSError:
            pass  # the client has gone


# --- invoke ---


def test_empty_lines_of_a_busy_service_do_not_stretch_the_timeout():
    """2026-12-29: DeepSeek was overloaded and the bot waited for minutes instead of 60 s."""
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), BusyDeepSeek) as server:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        provider = DeepSeekProvider(openai.OpenAI(api_key="k", base_url=url, max_retries=1))
        started = time.perf_counter()
        with pytest.raises(ProviderError) as caught:
            provider.invoke([], InvokeOptions(timeout_seconds=0.5))
        server.shutdown()
    assert caught.value.kind == "timeout"
    assert time.perf_counter() - started < 2


def test_invoke_uses_config_defaults():
    client = FakeOpenAI(content=" Hi ")
    messages = [{"role": "user", "content": "hi"}]
    result = DeepSeekProvider(client).invoke(messages)
    assert client.kwargs == {
        "model": config.DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": config.DEEPSEEK_TEMPERATURE,
        "max_tokens": config.DEEPSEEK_MAX_TOKENS,
        "timeout": config.DEEPSEEK_TIMEOUT_SECONDS,
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    assert (result.text, result.model) == ("Hi", "deepseek-flash")


def test_options_change_one_call():
    client = FakeOpenAI()
    options = InvokeOptions(temperature=0.0, max_tokens=5, timeout_seconds=3, json_mode=True)
    DeepSeekProvider(client).invoke([], options)
    sent = client.kwargs
    assert (sent["temperature"], sent["max_tokens"], sent["timeout"]) == (0.0, 5, 3)
    assert sent["response_format"] == {"type": "json_object"}


def test_usage_has_tokens_and_cost():
    usage = DeepSeekProvider(FakeOpenAI()).invoke([]).usage
    cost = (400 * 0.006 + 500 * 0.30 + 50 * 1.20) / 1_000_000  # cached tokens are cheaper
    assert usage == Usage(900, 50, 400, pytest.approx(cost))


def test_empty_content_and_missing_cache_field():
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=0)
    result = DeepSeekProvider(FakeOpenAI(content=None, usage=usage)).invoke([])
    assert result.text == "" and result.usage.cache_hit_tokens == 0


def test_our_settings_fit_the_model():
    assert config.DEEPSEEK_MAX_TOKENS <= config.DEEPSEEK_MAX_OUTPUT_TOKENS
    assert config.DEEPSEEK_MAX_OUTPUT_TOKENS < config.DEEPSEEK_CONTEXT_TOKENS


# --- errors ---


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (openai.APITimeoutError(request=REQUEST), "timeout"),
        (openai.APIConnectionError(message=SECRET, request=REQUEST), "unavailable"),
        (status_error(400), "bad_request"),
        (status_error(401), "auth"),
        (status_error(402), "no_balance"),
        (status_error(422), "bad_request"),
        (status_error(429), "rate_limit"),
        (status_error(500), "unavailable"),
        (status_error(503), "unavailable"),
        (status_error(504), "timeout"),
        (json.JSONDecodeError(SECRET, "", 0), "bad_response"),
        (openai.OpenAIError(SECRET), "bad_response"),
    ],
)
def test_errors_are_normalized_without_leaking(error, kind):
    with pytest.raises(ProviderError) as caught:
        DeepSeekProvider(FakeOpenAI(error=error)).invoke([])
    assert (caught.value.kind, caught.value.provider) == (kind, "deepseek")
    assert "secret" not in str(caught.value)
    assert str(normalize_error("qwen", error)).startswith("qwen: ")  # ready for Step 13


@pytest.mark.parametrize(
    ("finish", "kind"),
    [("insufficient_system_resource", "unavailable"), ("content_filter", "bad_response")],
)
def test_interrupted_reply_is_an_error(finish, kind):
    with pytest.raises(ProviderError) as caught:
        DeepSeekProvider(FakeOpenAI(finish=finish)).invoke([])
    assert caught.value.kind == kind


def test_reply_without_choices_is_an_error():
    client = FakeOpenAI()
    client.chat.completions.create = lambda **_: "<html>proxy page</html>"
    with pytest.raises(ProviderError, match="bad_response"):
        DeepSeekProvider(client).invoke([])


# --- key and client ---


def test_missing_key_is_a_clear_error(monkeypatch):
    set_key(monkeypatch, "")
    provider = open_providers()["deepseek"]  # opening needs no key
    with pytest.raises(ProviderError, match="DEEPSEEK_API_KEY is empty"):
        provider.invoke([])
    assert not provider.health().ok


def test_client_settings(monkeypatch):
    set_key(monkeypatch, "sk-test")
    provider = DeepSeekProvider()
    client = provider.client
    assert str(client.base_url).rstrip("/") == config.DEEPSEEK_BASE_URL
    assert client.max_retries == config.DEEPSEEK_MAX_RETRIES
    assert client.timeout == config.DEEPSEEK_TIMEOUT_SECONDS
    assert provider.client is client  # opened once


# --- health ---


def test_health_ok_is_free_and_quick():
    client = FakeOpenAI()
    health = DeepSeekProvider(client).health()
    assert health.ok and health.problem == ""
    assert client.kwargs is None  # no chat call, so no tokens
    assert client.options == {"timeout": config.HEALTH_TIMEOUT_SECONDS, "max_retries": 0}


def test_health_reports_problems_and_never_raises():
    down = DeepSeekProvider(FakeOpenAI(error=status_error(503))).health()
    assert not down.ok and "unavailable" in down.problem and "secret" not in down.problem
    retired = DeepSeekProvider(FakeOpenAI(models=["other"])).health()
    assert not retired.ok and "not offered" in retired.problem


# --- an answer in pieces ---


def pieces(*texts, finish="stop"):
    """Like DeepSeek: the usage comes with the last piece."""
    usage = SimpleNamespace(prompt_tokens=900, completion_tokens=50, prompt_cache_hit_tokens=400)
    for text in texts:
        choice = SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason=None)
        yield SimpleNamespace(model="deepseek-flash", choices=[choice], usage=None)
    if finish:
        choice = SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason=finish)
        yield SimpleNamespace(model="deepseek-flash", choices=[choice], usage=usage)


def streaming(stream):
    client = FakeOpenAI()
    client.chat.completions.create = lambda **kwargs: stream
    return DeepSeekProvider(client)


def test_pieces_are_shown_and_the_price_is_the_same():
    shown = []
    result = streaming(pieces("Re", "connect")).invoke([], on_text=shown.append)
    assert shown == ["Re", "Reconnect"] and result.text == "Reconnect"
    assert result.usage == DeepSeekProvider(FakeOpenAI()).invoke([]).usage


@pytest.mark.parametrize("finish", [None, "insufficient_system_resource"])
def test_answer_that_breaks_off_is_an_error(finish):
    with pytest.raises(ProviderError) as caught:
        streaming(pieces("Do not", finish=finish)).invoke([], on_text=lambda text: None)
    assert caught.value.kind == "unavailable"


def test_connection_lost_in_the_middle_is_an_error():
    def lost():
        yield from pieces("Do", finish=None)
        raise openai.APIConnectionError(request=REQUEST)

    with pytest.raises(ProviderError) as caught:
        streaming(lost()).invoke([], on_text=lambda text: None)
    assert caught.value.kind == "unavailable"


def test_slow_pieces_do_not_stretch_the_timeout():
    def slow():
        while True:
            time.sleep(0.05)
            yield from pieces("a", finish=None)

    started = time.perf_counter()
    with pytest.raises(ProviderError) as caught:
        streaming(slow()).invoke([], InvokeOptions(timeout_seconds=0.3), lambda text: None)
    assert caught.value.kind == "timeout" and time.perf_counter() - started < 1
