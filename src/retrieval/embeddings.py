"""Turn texts into vectors with Pinecone's hosted embedding model.

The model is asymmetric: stored chunks are embedded as "passage" and search
questions as "query". Using the wrong one makes search worse, so the two
come from two separate functions.

Settings (model, dimension, truncate) live in src/config.py.
"""

from collections.abc import Callable

from src import config

# Takes texts, returns one vector per text, in the same order.
Embedder = Callable[[list[str]], list[list[float]]]


def make_embedder(client, input_type: str) -> Embedder:
    """Build an embedding function. `client` is a pinecone.Pinecone (or a fake in tests)."""
    if input_type not in ("passage", "query"):
        raise ValueError(f"input_type must be 'passage' or 'query', got '{input_type}'")

    def embed(texts: list[str]) -> list[list[float]]:
        if not texts:
            raise ValueError("nothing to embed")
        if len(texts) > config.EMBED_MAX_TEXTS_PER_REQUEST:
            raise ValueError(
                f"{len(texts)} texts in one request; "
                f"the model accepts at most {config.EMBED_MAX_TEXTS_PER_REQUEST}"
            )
        response = client.inference.embed(
            model=config.EMBED_MODEL,
            inputs=texts,
            parameters={
                "input_type": input_type,
                "dimension": config.EMBED_DIMENSION,
                "truncate": config.EMBED_TRUNCATE,
            },
        )
        vectors = [list(item.values) for item in response.data]
        if len(vectors) != len(texts):
            raise ValueError(f"got {len(vectors)} vectors for {len(texts)} texts")
        for vector in vectors:
            if len(vector) != config.EMBED_DIMENSION:
                raise ValueError(
                    f"vector has {len(vector)} numbers, expected {config.EMBED_DIMENSION}"
                )
        return vectors

    return embed


def passage_embedder(client) -> Embedder:
    """For chunks stored in Pinecone (ingest)."""
    return make_embedder(client, "passage")


def query_embedder(client) -> Embedder:
    """For the user's search question."""
    return make_embedder(client, "query")
