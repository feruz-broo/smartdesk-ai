"""Tests for the sync: deterministic IDs, batch upsert, skip unchanged, delete stale.

No network: FakeStore stands in for the vector store and FakeIndex for a
Pinecone index.
"""

from types import SimpleNamespace

import pytest

from src import config
from src.retrieval.chunking import Document, read_document
from src.retrieval.metadata import ChunkRecord, build_records
from src.retrieval.pinecone_store import PineconeStore
from src.retrieval.sync import batched, plan_sync, sync_namespace


class FakeStore:
    """Keeps id -> record in memory and logs every call."""

    def __init__(self) -> None:
        self.data: dict[str, ChunkRecord] = {}
        self.upsert_calls: list[list[str]] = []
        self.delete_calls: list[list[str]] = []

    def existing_hashes(self, namespace: str) -> dict[str, str]:
        return {i: r.metadata.content_hash for i, r in self.data.items()}

    def upsert(self, records: list[ChunkRecord], namespace: str) -> None:
        self.upsert_calls.append([r.id for r in records])
        self.data.update({r.id: r for r in records})

    def delete(self, ids: list[str], namespace: str) -> None:
        self.delete_calls.append(list(ids))
        for i in ids:
            del self.data[i]


def corpus_records() -> list[ChunkRecord]:
    records = []
    for path in sorted(config.KB_DIR.glob("*.md")):
        records.extend(build_records(read_document(path)))
    return records


def make_doc(doc_id: str, body: str, version: str = "1.0") -> Document:
    metadata = {
        "doc_id": doc_id,
        "title": f"Doc {doc_id}",
        "version": version,
        "category": "vpn",
        "effective_date": "2025-01-01",
    }
    return Document(path=config.KB_DIR / f"{doc_id.lower()}.md", metadata=metadata, text=body)


def test_batched_splits_in_order():
    assert list(batched([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
    assert list(batched([], 3)) == []
    with pytest.raises(ValueError):
        list(batched([1], 0))


def test_first_run_uploads_everything_in_batches():
    records = corpus_records()
    store = FakeStore()
    plan = sync_namespace(store, records, "test", batch_size=10)
    assert len(plan.new) == len(records)
    assert plan.changed == plan.unchanged == plan.stale == []
    assert all(len(call) <= 10 for call in store.upsert_calls)
    assert len(store.upsert_calls) == -(-len(records) // 10)  # ceil
    assert sorted(store.data) == sorted(r.id for r in records)


def test_second_run_changes_nothing():
    records = corpus_records()
    store = FakeStore()
    sync_namespace(store, records, "test")
    store.upsert_calls.clear()

    plan = sync_namespace(store, corpus_records(), "test")  # rebuilt from the files
    assert len(plan.unchanged) == len(records)
    assert plan.to_upsert == plan.stale == []
    assert store.upsert_calls == store.delete_calls == []


def test_only_changed_chunk_is_uploaded():
    old = build_records(make_doc("KB-T-001", "## A\nOld text.\n"))
    other = build_records(make_doc("KB-T-002", "## B\nSame text.\n"))
    store = FakeStore()
    sync_namespace(store, old + other, "test")
    store.upsert_calls.clear()

    new = build_records(make_doc("KB-T-001", "## A\nNew text.\n"))
    plan = sync_namespace(store, new + other, "test")
    assert [r.id for r in plan.changed] == ["KB-T-001#000"]
    assert plan.unchanged == ["KB-T-002#000"]
    assert store.upsert_calls == [["KB-T-001#000"]]
    assert "New text." in store.data["KB-T-001#000"].text


def test_version_change_alone_is_uploaded():
    store = FakeStore()
    sync_namespace(store, build_records(make_doc("KB-T-001", "## A\nText.\n")), "test")
    newer = build_records(make_doc("KB-T-001", "## A\nText.\n", version="2.0"))
    plan = sync_namespace(store, newer, "test")
    assert [r.id for r in plan.changed] == ["KB-T-001#000"]


def test_stale_chunks_are_deleted():
    long_body = "".join(f"## Part {i}\n" + "Some words here. " * 60 + "\n\n" for i in range(4))
    store = FakeStore()
    sync_namespace(
        store,
        build_records(make_doc("KB-T-001", long_body), max_tokens=300, overlap_tokens=36)
        + build_records(make_doc("KB-T-002", "## B\nRemoved later.\n")),
        "test",
    )
    assert "KB-T-001#001" in store.data

    # KB-T-002 is removed and KB-T-001 now fits in one chunk.
    shorter = build_records(make_doc("KB-T-001", "## Part 0\nShort now.\n"))
    plan = sync_namespace(store, shorter, "test")
    assert "KB-T-002#000" in plan.stale
    assert "KB-T-001#001" in plan.stale
    assert sorted(store.data) == ["KB-T-001#000"]


def test_upload_happens_before_delete():
    calls = []
    store = FakeStore()
    store.data = {r.id: r for r in build_records(make_doc("KB-T-009", "## Z\nOld.\n"))}
    store.upsert = lambda records, ns: calls.append("upsert")
    store.delete = lambda ids, ns: calls.append("delete")
    sync_namespace(store, build_records(make_doc("KB-T-001", "## A\nNew.\n")), "test")
    assert calls == ["upsert", "delete"]


def test_dry_run_changes_nothing():
    store = FakeStore()
    plan = sync_namespace(store, corpus_records(), "test", dry_run=True)
    assert len(plan.new) > 0
    assert store.data == {} and store.upsert_calls == []


def test_empty_input_is_refused():
    store = FakeStore()
    sync_namespace(store, corpus_records(), "test")
    with pytest.raises(ValueError, match="refusing to empty"):
        sync_namespace(store, [], "test")
    assert len(store.data) > 0


def test_duplicate_ids_are_refused():
    records = build_records(make_doc("KB-T-001", "## A\nText.\n"))
    with pytest.raises(ValueError, match="duplicate"):
        plan_sync(records + records, {})


# --- PineconeStore with a fake Pinecone index ---


class FakeIndex:
    def __init__(self, stored: dict[str, dict]) -> None:
        self.stored = stored  # id -> metadata
        self.upserted: list[dict] = []
        self.deleted: list[str] = []

    def list(self, namespace, timeout=None):
        ids = sorted(self.stored)
        for start in range(0, len(ids), 2):  # pages of 2 ids
            yield SimpleNamespace(vectors=[SimpleNamespace(id=i) for i in ids[start : start + 2]])

    def fetch(self, ids, namespace, timeout=None):
        vectors = {i: SimpleNamespace(metadata=self.stored[i]) for i in ids if i in self.stored}
        return SimpleNamespace(vectors=vectors)

    def upsert(self, vectors, namespace, show_progress=False, timeout=None):
        self.upserted.extend(vectors)

    def delete(self, ids, namespace, timeout=None):
        self.deleted.extend(ids)


def test_pinecone_store_reads_hashes_across_pages():
    index = FakeIndex(
        {"A#000": {"content_hash": "h1"}, "A#001": {"content_hash": "h2"}, "B#000": {}}
    )
    hashes = PineconeStore(index).existing_hashes("test")
    assert hashes == {"A#000": "h1", "A#001": "h2", "B#000": ""}  # no hash -> "changed"


def test_pinecone_store_upserts_vectors_with_metadata_and_text():
    index = FakeIndex({})
    records = build_records(make_doc("KB-T-001", "## A\nText.\n"))
    store = PineconeStore(index, embed=lambda texts: [[0.1, 0.2] for _ in texts])
    store.upsert(records, "test")
    [vector] = index.upserted
    assert vector["id"] == "KB-T-001#000"
    assert vector["values"] == [0.1, 0.2]
    assert vector["metadata"]["content_hash"] == records[0].metadata.content_hash
    assert vector["metadata"]["text"] == records[0].text


def test_pinecone_store_refuses_upload_without_embedder():
    store = PineconeStore(FakeIndex({}))
    with pytest.raises(RuntimeError, match="Step 3"):
        store.upsert(build_records(make_doc("KB-T-001", "## A\nText.\n")), "test")


def test_pinecone_store_checks_embedder_output():
    store = PineconeStore(FakeIndex({}), embed=lambda texts: [])
    with pytest.raises(ValueError, match="0 vectors"):
        store.upsert(build_records(make_doc("KB-T-001", "## A\nText.\n")), "test")


# --- Namespaces: only dev and test ---


def test_allowed_namespaces_are_dev_and_test():
    assert config.PINECONE_NAMESPACES == ("dev", "test")
    assert config.PINECONE_NAMESPACE == "dev"
    for name in ("dev", "test"):
        assert config.validate_namespace(name) == name


@pytest.mark.parametrize("name", ["", "__default__", "prod", "Dev", "dev "])
def test_other_namespaces_are_refused(name):
    with pytest.raises(ValueError, match="not allowed"):
        config.validate_namespace(name)


def test_sync_refuses_unknown_namespace_before_touching_store():
    store = FakeStore()
    with pytest.raises(ValueError, match="not allowed"):
        sync_namespace(store, corpus_records(), "")
    assert store.data == {} and store.upsert_calls == []


def test_pinecone_store_refuses_unknown_namespace():
    index = FakeIndex({"A#000": {"content_hash": "h"}})
    store = PineconeStore(index, embed=lambda texts: [[0.0] for _ in texts])
    records = build_records(make_doc("KB-T-001", "## A\nText.\n"))
    for call in (
        lambda: store.existing_hashes("prod"),
        lambda: store.upsert(records, "prod"),
        lambda: store.delete(["A#000"], "prod"),
    ):
        with pytest.raises(ValueError, match="not allowed"):
            call()
    assert index.upserted == [] and index.deleted == []


def test_dev_and_test_are_kept_apart():
    """Syncing a different chunk size into test leaves dev as it was."""

    class TwoNamespaceStore:
        def __init__(self) -> None:
            self.spaces = {"dev": FakeStore(), "test": FakeStore()}

        def existing_hashes(self, namespace):
            return self.spaces[namespace].existing_hashes(namespace)

        def upsert(self, records, namespace):
            self.spaces[namespace].upsert(records, namespace)

        def delete(self, ids, namespace):
            self.spaces[namespace].delete(ids, namespace)

    store = TwoNamespaceStore()
    sync_namespace(store, corpus_records(), "dev")  # default size 500
    dev_before = dict(store.spaces["dev"].data)

    small = []
    for path in sorted(config.KB_DIR.glob("*.md")):
        small.extend(build_records(read_document(path), max_tokens=300, overlap_tokens=36))
    sync_namespace(store, small, "test")

    assert store.spaces["dev"].data == dev_before
    assert len(store.spaces["test"].data) == len(small) != len(dev_before)


# --- create_index_if_missing (Step 3b) ---


class FakeClient:
    def __init__(self, exists: bool) -> None:
        self.exists = exists
        self.created: dict | None = None

    def has_index(self, name):
        return self.exists

    def create_index(self, **kwargs):
        self.created = kwargs


def test_create_index_with_project_settings():
    from src.retrieval.pinecone_store import create_index_if_missing

    client = FakeClient(exists=False)
    assert create_index_if_missing(client) is True
    kw = client.created
    assert kw["name"] == config.PINECONE_INDEX_NAME
    assert kw["dimension"] == config.EMBED_DIMENSION == 1024
    assert kw["metric"] == "cosine"
    assert kw["deletion_protection"] == "enabled"
    assert (kw["spec"].cloud, kw["spec"].region) == ("aws", "us-east-1")
    assert kw["timeout"] == config.PINECONE_CREATE_TIMEOUT_SECONDS


def test_existing_index_is_not_recreated():
    from src.retrieval.pinecone_store import create_index_if_missing

    client = FakeClient(exists=True)
    assert create_index_if_missing(client) is False
    assert client.created is None
