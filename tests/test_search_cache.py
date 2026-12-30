"""Saved search results (src/search_cache.py), with fakes: free, no network."""

import pytest

from src import config, search_cache
from src.graph.nodes import Nodes
from src.search_cache import SearchCache, corpus_version
from src.tools.search_knowledge_base import SearchFilters
from tests.graph_fakes import World
from tests.test_graph import make_service
from tests.test_rewrite import result


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def cache():
    return SearchCache(Clock(), version=lambda: "v1")


def test_same_query_is_found_again(cache):
    cache.put("VPN-403 error?", result("VPN-403 error?", 0.9))
    assert cache.get("  vpn-403  ERROR ").hits[0].score == 0.9
    assert cache.get("VPN-502 error") is None


def test_forgotten_after_an_hour(cache):
    cache.put("vpn", result("vpn", 0.9))
    cache.clock.now += config.CACHE_SECONDS
    assert cache.get("vpn") is None


def test_changed_documents_filters_or_scope_need_a_new_search(cache):
    cache.put("vpn", result("vpn", 0.9))
    assert cache.get("vpn", SearchFilters(category="vpn")) is None
    assert cache.get("vpn", scope="finance") is None
    cache.version = lambda: "v2"
    assert cache.get("vpn") is None


def test_result_without_rerank_or_hits_is_not_saved(cache):
    cache.put("a", result("a", None))
    cache.put("b", result("b", 0.9).model_copy(update={"rerank_error": "ApiError"}))
    assert cache.saved == {}


def test_never_grows_without_end(cache, monkeypatch):
    monkeypatch.setattr(config, "CACHE_MAX_SEARCHES", 2)
    for query in ("a", "b", "c"):
        cache.put(query, result(query, 0.9))
    assert len(cache.saved) == 1 and cache.get("c")


def test_one_letter_in_a_document_changes_the_version(tmp_path, monkeypatch):
    monkeypatch.setattr(search_cache.config, "KB_DIR", tmp_path)
    (tmp_path / "a.md").write_text("8 characters", encoding="utf-8")
    before = corpus_version()
    assert corpus_version() == before
    (tmp_path / "a.md").write_text("9 characters", encoding="utf-8")
    assert corpus_version() != before


def test_second_user_gets_the_saved_search(tmp_path):
    world = World(tmp_path)
    world.answer = "NOT_FOUND"  # so the whole answer is not saved, only the search
    service = make_service(world, tmp_path)
    service.ask("t1", "ann", "VPN-403?")
    service.ask("t2", "bob", "vpn-403")
    assert world.queries == ["VPN-403?"]
    assert world.calls.count("answer") == 2  # the model still answers each user


def test_experiment_with_one_model_always_searches(tmp_path):
    world = World(tmp_path)
    world.scores = [0.9, 0.9]
    service = make_service(world, tmp_path, override="deepseek")
    service.ask("t1", "ann", "VPN-403?")
    service.ask("t2", "ann", "VPN-403?")
    assert len(world.queries) == 2


def test_every_graph_starts_empty(tmp_path):
    """The exam builds a new graph for every case, so no case can use the search of another."""
    deps = World(tmp_path).deps()
    first, second = Nodes(deps), Nodes(deps)
    first.searches.put("vpn", result("vpn", 0.9))
    assert second.searches.get("vpn") is None
