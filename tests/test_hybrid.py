"""Tests for RRF fusion and hybrid search (fake Pinecone, real BM25 code, no network)."""

from types import SimpleNamespace

import pytest

from src import config
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.sparse import BM25Index
from src.tools.search_knowledge_base import search_knowledge_base_hybrid
from tests.test_sparse import record


def test_rrf_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_rrf_found_by_both_wins():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d", "b"]])
    # b and c are in both lists; a and d in one only.
    assert [item for item, _ in fused[:2]] == ["c", "b"]


def test_rrf_weights_change_the_winner():
    rankings = [["dense_top"], ["sparse_top"]]
    assert reciprocal_rank_fusion(rankings, [1.0, 2.0])[0][0] == "sparse_top"
    assert reciprocal_rank_fusion(rankings, [2.0, 1.0])[0][0] == "dense_top"


def test_rrf_needs_one_weight_per_ranking():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], [1.0])


RECORDS = [
    record("KB-VPN-002#000", "VPN-403: access denied. Ask for VPN access."),
    record("KB-SW-004#000", "SW-403: blocked app. Software error.", "software"),
    record("KB-EMAIL-001#000", "Outlook sign-in problems and mailbox access.", "email"),
]


class FakeDenseIndex:
    """Returns the records in a fixed 'meaning' order, as Pinecone would."""

    def __init__(self, order: list[str]) -> None:
        self.order = order
        self.last_top_k = None

    def query(self, vector, top_k, namespace, filter, include_metadata, timeout):
        self.last_top_k = top_k
        by_id = {r.id: r for r in RECORDS}
        matches = []
        for place, chunk_id in enumerate(self.order[:top_k]):
            r = by_id[chunk_id]
            metadata = {**r.metadata.model_dump(), "text": r.text}
            if any(
                metadata.get(k) != c["$eq"] if "$eq" in c else metadata.get(k) in c["$nin"]
                for k, c in (filter or {}).items()
            ):
                continue
            matches.append(SimpleNamespace(id=chunk_id, score=0.5 - place * 0.1, metadata=metadata))
        return SimpleNamespace(matches=matches)


def fake_embed(texts):
    return [[0.0] * config.EMBED_DIMENSION for _ in texts]


def hybrid(query, dense_order, **kwargs):
    index = FakeDenseIndex(dense_order)
    result = search_knowledge_base_hybrid(
        query, index=index, embed_query=fake_embed, sparse_index=BM25Index(RECORDS), **kwargs
    )
    return result, index


def test_hybrid_fixes_dense_mixing_up_codes(monkeypatch):
    # Dense puts the wrong code first (VPN-403 for "SW-403"); BM25 puts the right one first.
    # With equal weights BM25 breaks the tie. (With the tuned 0.5 it would not: see next test.)
    monkeypatch.setattr(config, "HYBRID_SPARSE_WEIGHT", 1.0)
    result, _ = hybrid("SW-403", ["KB-VPN-002#000", "KB-SW-004#000", "KB-EMAIL-001#000"])
    assert result.citation_ids[0] == "KB-SW-004#000"
    assert result.mode == "hybrid"
    assert result.namespace == "dev"


def test_lower_sparse_weight_lets_dense_lead():
    # The tuned weights (1.0 / 0.5): dense place 1 beats BM25 place 1.
    assert (config.HYBRID_DENSE_WEIGHT, config.HYBRID_SPARSE_WEIGHT) == (1.0, 0.5)
    result, _ = hybrid("SW-403", ["KB-VPN-002#000", "KB-SW-004#000", "KB-EMAIL-001#000"])
    assert result.citation_ids[:2] == ["KB-VPN-002#000", "KB-SW-004#000"]


def test_hybrid_keeps_dense_only_matches():
    # "cannot log in" shares no word with any chunk: BM25 finds nothing, dense still does.
    result, _ = hybrid("cannot log in", ["KB-EMAIL-001#000", "KB-VPN-002#000", "KB-SW-004#000"])
    assert "KB-EMAIL-001#000" in result.citation_ids  # found by meaning only


def test_hybrid_ranks_scores_and_top_k():
    result, index = hybrid(
        "VPN-403 access", ["KB-VPN-002#000", "KB-SW-004#000", "KB-EMAIL-001#000"], top_k=2
    )
    assert len(result.hits) == 2
    assert [h.rank for h in result.hits] == [1, 2]
    assert result.hits[0].score >= result.hits[1].score
    assert result.hits[0].text.startswith("VPN-403")
    assert index.last_top_k == config.HYBRID_CANDIDATES  # more candidates than shown


def test_hybrid_applies_filters_to_both_searches():
    result, _ = hybrid(
        "403 access",
        ["KB-VPN-002#000", "KB-SW-004#000", "KB-EMAIL-001#000"],
        filters={"category": "software"},
    )
    assert result.citation_ids == ["KB-SW-004#000"]
