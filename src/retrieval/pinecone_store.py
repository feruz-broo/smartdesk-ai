"""Pinecone side of the sync: read stored hashes, upsert, delete.

Each record is stored as one vector:
    id       = chunk_id (KB-VPN-002#000)
    values   = embedding of the chunk text
    metadata = the 9 metadata fields + "text" (the chunk itself, for answers)

The embedding function is passed in from outside. The embedding model is
chosen in Step 3; until then upsert() refuses to run.
"""

from collections.abc import Callable

from src import config
from src.retrieval.metadata import ChunkRecord
from src.retrieval.sync import batched

# Takes chunk texts, returns one vector per text, in the same order.
Embedder = Callable[[list[str]], list[list[float]]]


class PineconeStore:
    def __init__(
        self,
        index,
        embed: Embedder | None = None,
        timeout: float = config.PINECONE_TIMEOUT_SECONDS,
    ) -> None:
        self.index = index  # a pinecone Index (or a fake one in tests)
        self.embed = embed
        self.timeout = timeout

    def existing_hashes(self, namespace: str) -> dict[str, str]:
        config.validate_namespace(namespace)
        ids = [
            item.id
            for page in self.index.list(namespace=namespace, timeout=self.timeout)
            for item in page.vectors
        ]
        hashes = {}
        for batch in batched(ids, config.FETCH_BATCH_SIZE):
            response = self.index.fetch(ids=batch, namespace=namespace, timeout=self.timeout)
            for vector_id, vector in response.vectors.items():
                # No hash stored means "unknown", so the chunk counts as changed.
                hashes[vector_id] = (vector.metadata or {}).get("content_hash", "")
        # list() and fetch() run one after another, so an id can vanish in between.
        for vector_id in ids:
            hashes.setdefault(vector_id, "")
        return hashes

    def upsert(self, records: list[ChunkRecord], namespace: str) -> None:
        config.validate_namespace(namespace)
        if self.embed is None:
            raise RuntimeError("no embedding model yet: it is chosen in Step 3 of the plan")
        values = self.embed([r.text for r in records])
        if len(values) != len(records):
            raise ValueError(f"embedder returned {len(values)} vectors for {len(records)} texts")
        vectors = [
            {"id": r.id, "values": v, "metadata": {**r.metadata.model_dump(), "text": r.text}}
            for r, v in zip(records, values, strict=True)
        ]
        self.index.upsert(
            vectors=vectors, namespace=namespace, show_progress=False, timeout=self.timeout
        )

    def delete(self, ids: list[str], namespace: str) -> None:
        config.validate_namespace(namespace)
        self.index.delete(ids=ids, namespace=namespace, timeout=self.timeout)


def open_index():
    """Connect to the project's Pinecone index. Needs PINECONE_API_KEY in .env."""
    from pinecone import Pinecone

    key = config.get_secrets().pinecone_api_key.get_secret_value()
    if not key:
        raise RuntimeError("PINECONE_API_KEY is empty: put it in .env (see .env.example)")
    client = Pinecone(api_key=key)
    if not client.has_index(config.PINECONE_INDEX_NAME):
        raise RuntimeError(
            f"Pinecone index '{config.PINECONE_INDEX_NAME}' does not exist yet: "
            "it is created in Step 3, after the embedding model is chosen"
        )
    return client.Index(config.PINECONE_INDEX_NAME)
