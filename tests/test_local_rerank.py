"""The local reranker: off by default, same score scale as Pinecone, no real server needed."""

import hashlib
import json

import httpx
import pytest

from scripts import cloud_secrets, local_rerank
from src import config
from src.retrieval import rerank as module
from src.retrieval.rerank import LocalRerankUnavailable, default_reranker, make_local_reranker
from tests.test_rerank import search


def local(handler):
    transport = httpx.MockTransport(handler)
    return make_local_reranker(httpx.Client(base_url="http://127.0.0.1:8090", transport=transport))


def scores(*values):
    results = [{"index": i, "relevance_score": value} for i, value in enumerate(values)]
    return lambda request: httpx.Response(200, json={"results": results})


@pytest.fixture
def fresh(monkeypatch):
    """No .env and no remembered connection, before and after the test."""
    monkeypatch.setitem(config.Secrets.model_config, "env_file", None)
    monkeypatch.delenv("RERANK_LOCAL_URL", raising=False)
    default_reranker.cache_clear()
    yield monkeypatch
    default_reranker.cache_clear()


def test_the_bot_uses_pinecone_by_default(fresh):
    fresh.setattr(module, "open_client", lambda **kwargs: "pinecone")
    fresh.setattr(module, "make_reranker", lambda client: client)
    fresh.setattr(module, "make_local_reranker", lambda client: "local")
    assert default_reranker() == "pinecone"
    assert module.rerank_name() == config.RERANK_MODEL


def test_the_setting_switches_to_the_local_model_and_the_name_says_so(fresh):
    fresh.setenv("RERANK_LOCAL_URL", "http://127.0.0.1:8090")
    fresh.setattr(module, "make_local_reranker", lambda client: str(client.base_url))
    assert default_reranker().startswith("http://127.0.0.1:8090")
    assert module.rerank_name().endswith("(local)")


def test_the_online_app_never_gets_the_local_address():
    keys = config.Secrets(_env_file=None, rerank_local_url="http://127.0.0.1:8090")
    assert "RERANK_LOCAL_URL" not in cloud_secrets.to_toml(keys, "password")


def test_raw_scores_become_0_to_1_best_first():
    ranked = local(scores(-10.5, 0.0, 5.5))("question", ["a", "b", "c"])
    assert [position for position, _ in ranked] == [2, 1, 0]
    assert [round(score, 3) for _, score in ranked] == [0.996, 0.5, 0.0]


def test_the_question_and_all_texts_are_sent():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content), path=request.url.path)
        return scores(1.0, 2.0)(request)

    local(handler)("question", ["a", "b"])
    assert seen == {"query": "question", "documents": ["a", "b"], "path": "/v1/rerank"}


def test_a_missing_text_is_an_error():
    with pytest.raises(ValueError):
        local(scores(1.0))("question", ["a", "b"])


def test_switched_off_server_falls_back_to_hybrid_and_says_why():
    def refused(request):
        raise httpx.ConnectError("refused")

    result = search(local(refused))
    assert (result.mode, result.rerank_error) == ("hybrid", "LocalRerankUnavailable")


def test_server_error_is_unavailable_too():
    with pytest.raises(LocalRerankUnavailable):
        local(lambda request: httpx.Response(500))("question", ["a", "b"])


def test_server_listens_only_on_this_computer(tmp_path):
    command = local_rerank.command(tmp_path)
    assert command[command.index("--host") + 1] == "127.0.0.1"


@pytest.mark.parametrize("right", [True, False])
def test_download_is_kept_only_with_the_right_checksum(tmp_path, monkeypatch, right):
    class Reply(httpx.Response):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    request = httpx.Request("GET", "https://example.com")
    monkeypatch.setattr(
        httpx, "stream", lambda *a, **k: Reply(200, content=b"model", request=request)
    )
    target = tmp_path / "model.gguf"
    expected = hashlib.sha256(b"model" if right else b"other").hexdigest()
    if right:
        local_rerank.download("https://example.com", target, expected)
        assert target.read_bytes() == b"model"
    else:
        with pytest.raises(SystemExit):
            local_rerank.download("https://example.com", target, expected)
        assert list(tmp_path.iterdir()) == []
