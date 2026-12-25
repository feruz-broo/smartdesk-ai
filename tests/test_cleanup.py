"""Tests for the outdated-document filter and deduplication (Step 7), no network."""

import pytest

from src.retrieval import cleanup
from src.retrieval.cleanup import drop_duplicates, outdated_doc_ids, text_key
from src.retrieval.sparse import default_index
from src.tools.search_knowledge_base import (
    SearchFilters,
    search_knowledge_base_reranked,
    search_knowledge_base_sparse,
)
from tests.test_search_knowledge_base import fake_embed, index  # noqa: F401  (fixture)

OUTDATED = {"KB-EMAIL-005", "KB-PRN-005", "KB-PWD-001", "KB-SW-005", "KB-VPN-004", "KB-WIFI-005"}


def keep_order(query, texts):
    return [(i, 1.0 - i / 100) for i in range(len(texts))]


def app_search(fake_index, query="remote access policy", **kwargs):
    return search_knowledge_base_reranked(
        query,
        index=fake_index,
        embed_query=fake_embed,
        sparse_index=default_index(),
        rerank=keep_order,
        **kwargs,
    )


def docs(result):
    return {hit.doc_id for hit in result.hits}


def test_outdated_documents_come_from_the_kb_files():
    assert set(outdated_doc_ids()) == OUTDATED


def test_app_search_has_no_outdated_documents(index):  # noqa: F811
    index.scores = {"KB-VPN-004#000": 0.99, "KB-VPN-005#000": 0.98}  # the old one wins by meaning
    result = app_search(index, top_k=20)
    assert result.citation_ids[0] == "KB-VPN-005#000"
    assert not docs(result) & OUTDATED
    assert len(result.hits) == 20  # their places went to other documents


def test_outdated_documents_can_be_asked_for(index):  # noqa: F811
    index.scores = {"KB-VPN-004#000": 0.99}
    assert "KB-VPN-004" in docs(app_search(index, include_outdated=True))
    assert docs(app_search(index, filters={"doc_id": "KB-VPN-004"})) == {"KB-VPN-004"}
    old = app_search(index, filters={"category": "vpn", "version": "1.0"})
    assert docs(old) == {"KB-VPN-004"}


def test_category_works_together_with_current_only(index):  # noqa: F811
    result = app_search(index, filters={"category": "vpn"}, top_k=20)
    assert docs(result) == {"KB-VPN-001", "KB-VPN-002", "KB-VPN-003", "KB-VPN-005"}


def test_pinecone_filter():
    assert SearchFilters().to_pinecone() is None
    both = SearchFilters(category="vpn", current_only=True).to_pinecone()
    assert both["category"] == {"$eq": "vpn"}
    assert set(both["doc_id"]["$nin"]) == OUTDATED


def test_sparse_search_skips_outdated_documents():
    query = "KESTREL-OFFICE shared password"  # words of the obsolete Wi-Fi guide
    assert "KB-WIFI-005" in docs(search_knowledge_base_sparse(query))
    assert "KB-WIFI-005" not in docs(search_knowledge_base_sparse(query, {"current_only": True}))


def test_same_text_under_another_title_is_a_duplicate():
    assert text_key("# Old title\nOpen  the Tray.") == text_key("# New\n\nopen the tray")


@pytest.mark.parametrize("other", ["Limit: 50 GB", "Limit: 10 MB"])
def test_different_numbers_or_units_are_not_duplicates(other):
    assert text_key("Limit: 10 GB") != text_key(other)


def test_drop_duplicates_keeps_the_best_place():
    hits = search_knowledge_base_sparse("VPN-403 access", top_k=3).hits
    copy = hits[0].model_copy(update={"citation_id": "KB-VPN-099#000", "rank": 4})
    unique = drop_duplicates([hits[0], copy, hits[1], hits[2]])
    assert [h.citation_id for h in unique] == [h.citation_id for h in hits]
    assert [h.rank for h in unique] == [1, 2, 3]


def test_reranker_does_not_see_duplicates(index, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cleanup, "text_key", lambda text: "same")
    assert len(app_search(index).hits) == 1
