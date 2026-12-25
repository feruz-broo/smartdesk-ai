"""Tests for search_knowledge_base with a fake index and a fake embedder (no network).

The fake index is filled the same way the real one will be: through
PineconeStore.upsert with records built from data/kb.
"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src import config
from src.retrieval.chunking import read_document
from src.retrieval.metadata import build_records
from src.retrieval.pinecone_store import PineconeStore
from src.tools.search_knowledge_base import SearchFilters, search_knowledge_base


def fake_embed(texts):
    return [[0.0] * config.EMBED_DIMENSION for _ in texts]


class FakeIndex:
    """Stores upserted vectors; query() applies $eq filters and fixed scores."""

    def __init__(self) -> None:
        self.vectors: dict[str, dict] = {}
        self.scores: dict[str, float] = {}
        self.last_query: dict = {}

    def upsert(self, vectors, namespace, show_progress=False, timeout=None):
        self.vectors.update({v["id"]: v["metadata"] for v in vectors})

    def query(self, vector, top_k, namespace, filter, include_metadata, timeout):
        self.last_query = {"top_k": top_k, "namespace": namespace, "filter": filter}
        rows = [
            (vid, md)
            for vid, md in self.vectors.items()
            if all(
                md.get(k) == cond["$eq"] if "$eq" in cond else md.get(k) not in cond["$nin"]
                for k, cond in (filter or {}).items()
            )
        ]
        matches = [
            SimpleNamespace(id=vid, score=self.scores.get(vid, 0.1), metadata=md)
            for vid, md in rows
        ]
        # Like Pinecone: keep the top_k best scores...
        best = sorted(matches, key=lambda m: m.score, reverse=True)[:top_k]
        # ...but return them out of order on purpose: the tool must sort by score.
        best.sort(key=lambda m: m.id)
        return SimpleNamespace(matches=best)


@pytest.fixture
def index() -> FakeIndex:
    index = FakeIndex()
    records = []
    for path in sorted(config.KB_DIR.glob("*.md")):
        records.extend(build_records(read_document(path)))
    store = PineconeStore(index, embed=fake_embed)
    for start in range(0, len(records), config.UPSERT_BATCH_SIZE):
        store.upsert(records[start : start + config.UPSERT_BATCH_SIZE], "dev")
    return index


def search(index, query="VPN error", **kwargs):
    return search_knowledge_base(query, index=index, embed_query=fake_embed, **kwargs)


def test_hits_are_ranked_by_score_with_citation_ids(index):
    index.scores = {"KB-VPN-002#000": 0.91, "KB-VPN-001#000": 0.85, "KB-WIFI-001#000": 0.40}
    result = search(index, top_k=3)
    assert result.citation_ids == ["KB-VPN-002#000", "KB-VPN-001#000", "KB-WIFI-001#000"]
    assert [h.rank for h in result.hits] == [1, 2, 3]
    assert [h.score for h in result.hits] == [0.91, 0.85, 0.40]


def test_hit_carries_text_and_metadata(index):
    index.scores = {"KB-VPN-002#000": 0.9}
    hit = search(index, top_k=1).hits[0]
    assert hit.citation_id == "KB-VPN-002#000"
    assert hit.doc_id == "KB-VPN-002"
    assert hit.category == "vpn"
    assert hit.source.startswith("data/kb/")
    assert hit.text.startswith("# ")  # chunk starts with the document title


def test_default_is_top_5_in_dev(index):
    result = search(index)
    assert len(result.hits) == 5
    assert index.last_query["top_k"] == 5
    assert index.last_query["namespace"] == "dev"
    assert index.last_query["filter"] is None


def test_category_filter_is_sent_and_applied(index):
    result = search(index, filters={"category": "printers"}, top_k=25)
    assert index.last_query["filter"] == {"category": {"$eq": "printers"}}
    assert result.hits and all(h.category == "printers" for h in result.hits)


def test_several_filters_are_combined():
    filters = SearchFilters(category="passwords", version="2.0")
    assert filters.to_pinecone() == {
        "category": {"$eq": "passwords"},
        "version": {"$eq": "2.0"},
    }


def test_doc_id_filter(index):
    result = search(index, filters={"doc_id": "KB-PWD-002"}, top_k=10)
    assert result.hits and {h.doc_id for h in result.hits} == {"KB-PWD-002"}


def test_test_namespace_can_be_used(index):
    search(index, namespace="test")
    assert index.last_query["namespace"] == "test"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 1001},
        {"top_k": 0},
        {"top_k": 26},
        {"filters": {"category": "hardware"}},
        {"filters": {"doc_id": "vpn-002"}},
        {"filters": {"status": "current"}},  # unknown filter field
    ],
)
def test_bad_arguments_are_refused(index, kwargs):
    kwargs = {"query": "VPN error", **kwargs}
    with pytest.raises(ValidationError):
        search_knowledge_base(**kwargs, index=index, embed_query=fake_embed)


def test_unknown_namespace_is_refused(index):
    with pytest.raises(ValueError, match="not allowed"):
        search(index, namespace="prod")


def test_query_is_stripped_and_embedded_as_query(index):
    seen = []

    def embed(texts):
        seen.extend(texts)
        return fake_embed(texts)

    result = search_knowledge_base("  VPN-403  ", index=index, embed_query=embed)
    assert seen == ["VPN-403"]
    assert result.query == "VPN-403"


def test_match_without_text_is_skipped(index):
    index.vectors["KB-OLD-001#000"] = {"doc_id": "KB-OLD-001"}  # no text
    index.scores = {"KB-OLD-001#000": 0.99, "KB-VPN-002#000": 0.9}
    result = search(index, top_k=2)
    assert "KB-OLD-001#000" not in result.citation_ids
    assert result.hits[0].rank == 1


def test_no_matches_gives_empty_result(index):
    result = search(index, filters={"doc_id": "KB-VPN-999"})
    assert result.hits == [] and result.citation_ids == []


def test_category_list_matches_manifest():
    import csv

    with open(config.ROOT / "data" / "manifest.csv", encoding="utf-8") as f:
        categories = {row["category"] for row in csv.DictReader(f)}
    assert categories == set(config.KB_CATEGORIES)
    assert set(SearchFilters.model_fields["category"].annotation.__args__[0].__args__) == set(
        config.KB_CATEGORIES
    )
