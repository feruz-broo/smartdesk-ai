"""Pinecone side of the sync: read stored hashes, upsert, delete.

Each record is stored as one vector:
    id       = chunk_id (KB-VPN-002#000)
    values   = embedding of the chunk text
    metadata = the 9 metadata fields + "text" (the chunk itself, for answers)

The embedding function is passed in from outside (src/retrieval/embeddings.py,
passage_embedder); without one, upsert() refuses to run.
"""

from src import config
from src.retrieval.embeddings import Embedder
from src.retrieval.metadata import ChunkRecord
from src.retrieval.sync import batched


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
            raise RuntimeError("no embedder given: pass passage_embedder(client) (Step 3)")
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


def open_client(**options):
    """Pinecone client (index, embedding, rerank). Needs PINECONE_API_KEY in .env.

    `options` go to the client, e.g. timeout=10.
    """
    from pinecone import Pinecone

    key = config.get_secrets().pinecone_api_key.get_secret_value()
    if not key:
        raise RuntimeError("PINECONE_API_KEY is empty: put it in .env (see .env.example)")
    return Pinecone(api_key=key, **options)


def open_index(client=None):
    """Connect to the project's Pinecone index."""
    client = client or open_client()
    if not client.has_index(config.PINECONE_INDEX_NAME):
        raise RuntimeError(
            f"Pinecone index '{config.PINECONE_INDEX_NAME}' does not exist yet: "
            "it is created in Step 3b (first upload)"
        )
    return client.Index(config.PINECONE_INDEX_NAME)


def create_index_if_missing(client=None) -> bool:
    """Create the project index (Step 3b) if it does not exist. True if created.

    Serverless, dense, 1024 dimensions, cosine, AWS us-east-1 (free Starter plan),
    with deletion protection. Waits until the index is ready.
    """
    from pinecone import ServerlessSpec

    client = client or open_client()
    if client.has_index(config.PINECONE_INDEX_NAME):
        return False
    client.create_index(
        name=config.PINECONE_INDEX_NAME,
        spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
        dimension=config.EMBED_DIMENSION,
        metric=config.EMBED_METRIC,
        vector_type="dense",
        deletion_protection=config.PINECONE_DELETION_PROTECTION,
        timeout=config.PINECONE_CREATE_TIMEOUT_SECONDS,
        tags={"project": "smartdesk-ai", "embed_model": config.EMBED_MODEL},
    )
    return True
