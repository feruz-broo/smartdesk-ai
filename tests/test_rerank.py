"""Tests for reranking (Step 7): fake Pinecone and fake reranker, no network."""

import inspect
from types import SimpleNamespace

import pytest

from src import config
from src.answer import answer_question
from src.retrieval.rerank import RERANK_UNAVAILABLE, make_reranker
from src.retrieval.sparse import BM25Index
from src.tools.search_knowledge_base import search_knowledge_base_reranked
from tests.test_hybrid import RECORDS, FakeDenseIndex, fake_embed

ORDER = ["KB-VPN-002#000", "KB-SW-004#000", "KB-EMAIL-001#000"]


def fake_client(data):
    calls = []

    def rerank(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(index=i, score=s) for i, s in data])

    return SimpleNamespace(inference=SimpleNamespace(rerank=rerank)), calls


def search(rerank, order=ORDER, **kwargs):
    return search_knowledge_base_reranked(
        "VPN-403 access",
        index=FakeDenseIndex(order),
        embed_query=fake_embed,
        sparse_index=BM25Index(RECORDS),
        rerank=rerank,
        **kwargs,
    )


def test_reranker_sends_config_and_sorts_by_score():
    client, calls = fake_client([(0, 0.1), (1, 0.9)])
    assert make_reranker(client)("question", ["a", "b"]) == [(1, 0.9), (0, 0.1)]
    assert calls[0]["model"] == config.RERANK_MODEL
    assert calls[0]["documents"] == ["a", "b"]
    assert calls[0]["parameters"] == {"truncate": config.RERANK_TRUNCATE}


def test_reranker_refuses_missing_results():
    client, _ = fake_client([(0, 0.5)])
    with pytest.raises(ValueError):
        make_reranker(client)("question", ["a", "b"])


def test_rerank_changes_the_order_and_keeps_text_with_its_id():
    def email_first(query, texts):
        best = next(i for i, text in enumerate(texts) if "Outlook" in text)
        rest = [i for i in range(len(texts)) if i != best]
        return [(best, 0.9)] + [(i, 0.1) for i in rest]

    result = search(email_first)
    assert result.mode == "reranked"
    assert result.citation_ids[0] == "KB-EMAIL-001#000"
    assert result.hits[0].text.startswith("Outlook")
    assert [h.rank for h in result.hits] == [1, 2, 3]
    assert result.hits[0].score == 0.9


def test_reranker_sees_all_candidates_but_only_top_k_come_back():
    seen = []

    def rerank(query, texts):
        seen.extend(texts)
        return [(i, 1.0 - i / 10) for i in range(len(texts))]

    result = search(rerank, top_k=1)
    assert len(seen) == 3
    assert len(result.hits) == 1


@pytest.mark.parametrize("error", RERANK_UNAVAILABLE)
def test_unavailable_reranker_falls_back_to_hybrid(error):
    def broken(query, texts):
        raise error.__new__(error)

    result = search(broken, top_k=2)
    assert result.mode == "hybrid"
    assert result.rerank_error == error.__name__
    assert result.citation_ids[0] == "KB-VPN-002#000"
    assert len(result.hits) == 2


def test_other_errors_are_not_hidden():
    def broken(query, texts):
        raise ValueError("bug")

    with pytest.raises(ValueError, match="bug"):
        search(broken)


def test_one_candidate_does_not_spend_a_request():
    def must_not_run(query, texts):
        raise AssertionError("reranker was called")

    result = search(must_not_run, filters={"category": "software"})
    assert result.citation_ids == ["KB-SW-004#000"]


def test_app_answers_with_reranked_search_by_default():
    default = inspect.signature(answer_question).parameters["search"].default
    assert default is search_knowledge_base_reranked


def test_limits_from_the_plan():
    assert 15 <= config.RERANK_CANDIDATES <= 25
    assert 3 <= config.ANSWER_MAX_CHUNKS <= 6
