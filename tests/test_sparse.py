"""Tests for BM25 sparse search (local, no network)."""

import pytest
from pydantic import ValidationError

from src.retrieval.metadata import ChunkMetadata, ChunkRecord
from src.retrieval.sparse import BM25Index, default_index, tokenize
from src.tools.search_knowledge_base import search_knowledge_base_sparse


def record(chunk_id: str, text: str, category: str = "vpn") -> ChunkRecord:
    doc_id = chunk_id.split("#")[0]
    metadata = ChunkMetadata(
        doc_id=doc_id,
        chunk_id=chunk_id,
        title=f"Title of {doc_id}",
        section="Section",
        source=f"data/kb/{doc_id.lower()}.md",
        version="1.0",
        category=category,
        effective_date="2025-01-01",
        content_hash="x",
    )
    return ChunkRecord(id=chunk_id, text=text, metadata=metadata)


@pytest.fixture
def small_index() -> BM25Index:
    return BM25Index(
        [
            record("KB-VPN-002#000", "VPN-403: access denied. Ask for VPN access."),
            record("KB-SW-004#000", "SW-403: blocked app. Software error.", "software"),
            record("KB-PRN-002#000", "Printer error: paper jam. Open the tray.", "printers"),
        ]
    )


def test_tokenize_keeps_codes_whole_and_split():
    assert tokenize("VPN-403: Access denied") == ["vpn-403", "vpn", "403", "access", "denied"]


def test_tokenize_drops_stopwords_and_keeps_hex_codes():
    assert tokenize("What is the 0x80070005 error?") == ["0x80070005", "error"]


def test_exact_code_wins_over_similar_code(small_index):
    hits = small_index.search("SW-403", top_k=3)
    assert hits[0].record.id == "KB-SW-004#000"
    # VPN-403 shares only "403", so it scores lower.
    scores = {h.record.id: h.score for h in hits}
    assert scores["KB-SW-004#000"] > scores["KB-VPN-002#000"]


def test_no_shared_words_returns_nothing(small_index):
    assert small_index.search("keyboard mouse", top_k=5) == []


def test_filters_and_top_k(small_index):
    hits = small_index.search("error", top_k=5, filters={"category": "printers"})
    assert [h.record.id for h in hits] == ["KB-PRN-002#000"]
    assert len(small_index.search("error 403", top_k=1)) == 1


def test_rare_word_counts_more_than_common_word(small_index):
    # "error" is in 2 of 3 chunks, "jam" in 1: "jam" must have the higher IDF.
    assert small_index.idf["jam"] > small_index.idf["error"]


def test_empty_index_is_an_error():
    with pytest.raises(ValueError):
        BM25Index([])


def test_tool_returns_search_result(small_index):
    result = search_knowledge_base_sparse("VPN-403 access", top_k=2, index=small_index)
    assert result.mode == "sparse"
    assert result.namespace == "local"
    assert result.citation_ids[0] == "KB-VPN-002#000"
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    assert result.hits[0].title == "Title of KB-VPN-002"


def test_tool_checks_arguments(small_index):
    with pytest.raises(ValidationError):
        search_knowledge_base_sparse("   ", index=small_index)
    with pytest.raises(ValidationError):
        search_knowledge_base_sparse("vpn", {"owner": "x"}, index=small_index)


def test_real_kb_error_codes_find_their_documents():
    """On the real data/kb: an error code finds the document that defines it."""
    index = default_index()
    for code, doc_id in [("VPN-403", "KB-VPN-002"), ("SW-1603", "KB-SW-004")]:
        assert index.search(code, top_k=1)[0].record.metadata.doc_id == doc_id
