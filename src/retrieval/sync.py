"""Keep a vector store in step with the knowledge base.

Rules (Step 2 of the plan):
- Deterministic IDs: a chunk's id is its chunk_id (KB-VPN-002#000), so a
  second run overwrites the same records instead of adding copies.
- Skip unchanged: a chunk whose content_hash matches the stored one is not
  embedded or uploaded again.
- Batch upsert: new and changed chunks are sent in batches.
- Delete stale: ids in the store that the knowledge base no longer produces
  (a removed document, or a document that now has fewer chunks) are deleted.

This module knows nothing about Pinecone: it talks to any object with the
three methods of VectorStore, so the tests can use a fake store.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from src import config
from src.retrieval.metadata import ChunkRecord

T = TypeVar("T")


class VectorStore(Protocol):
    def existing_hashes(self, namespace: str) -> dict[str, str]:
        """Map of every stored id in the namespace to its content_hash."""
        ...

    def upsert(self, records: list[ChunkRecord], namespace: str) -> None: ...

    def delete(self, ids: list[str], namespace: str) -> None: ...


@dataclass
class SyncPlan:
    new: list[ChunkRecord] = field(default_factory=list)
    changed: list[ChunkRecord] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)

    @property
    def to_upsert(self) -> list[ChunkRecord]:
        return self.new + self.changed

    def summary(self) -> str:
        return (
            f"new {len(self.new)}, changed {len(self.changed)}, "
            f"unchanged {len(self.unchanged)}, stale {len(self.stale)}"
        )


def batched(items: Sequence[T], size: int) -> Iterator[list[T]]:
    """Split items into lists of at most `size`, keeping the order."""
    if size < 1:
        raise ValueError(f"batch size must be at least 1, got {size}")
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def plan_sync(records: list[ChunkRecord], existing: dict[str, str]) -> SyncPlan:
    """Compare the chunks we have now with what the store holds."""
    ids = [r.id for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids: refusing to sync")

    plan = SyncPlan()
    for record in records:
        stored_hash = existing.get(record.id)
        if stored_hash is None:
            plan.new.append(record)
        elif stored_hash != record.metadata.content_hash:
            plan.changed.append(record)
        else:
            plan.unchanged.append(record.id)
    current = set(ids)
    plan.stale = sorted(i for i in existing if i not in current)
    return plan


def sync_namespace(
    store: VectorStore,
    records: list[ChunkRecord],
    namespace: str,
    batch_size: int = config.UPSERT_BATCH_SIZE,
    dry_run: bool = False,
) -> SyncPlan:
    """Upload new and changed chunks, then delete stale ones.

    Upload comes first, so search never sees a moment with the old chunks
    deleted and the new ones not there yet. With dry_run, only plan.
    """
    config.validate_namespace(namespace)
    if not records:
        # An empty list would mark every stored chunk as stale and delete them all.
        raise ValueError("no chunks to sync: refusing to empty the namespace")

    plan = plan_sync(records, store.existing_hashes(namespace))
    if dry_run:
        return plan
    for batch in batched(plan.to_upsert, batch_size):
        store.upsert(batch, namespace)
    for batch in batched(plan.stale, batch_size):
        store.delete(batch, namespace)
    return plan
