"""Tests for the embedding functions, with a fake Pinecone client (no network)."""

from types import SimpleNamespace

import pytest

from src import config
from src.retrieval.embeddings import make_embedder, passage_embedder, query_embedder


class FakeClient:
    """Mimics pinecone.Pinecone().inference.embed and records each call."""

    def __init__(self, dimension: int = config.EMBED_DIMENSION, drop_one: bool = False) -> None:
        self.calls: list[dict] = []
        self.dimension = dimension
        self.drop_one = drop_one
        self.inference = SimpleNamespace(embed=self._embed)

    def _embed(self, model, inputs, parameters):
        self.calls.append({"model": model, "inputs": list(inputs), "parameters": parameters})
        data = [SimpleNamespace(values=[float(i)] * self.dimension) for i in range(len(inputs))]
        return SimpleNamespace(data=data[:-1] if self.drop_one else data)


def test_model_settings_are_fixed():
    assert config.EMBED_MODEL == "llama-text-embed-v2"
    assert config.EMBED_DIMENSION == 1024
    assert config.EMBED_METRIC == "cosine"
    assert config.EMBED_TRUNCATE == "NONE"
    # The model takes at most 96 texts per request, so upsert batches must fit.
    assert config.UPSERT_BATCH_SIZE <= config.EMBED_MAX_TEXTS_PER_REQUEST == 96


def test_passage_embedder_sends_fixed_settings():
    client = FakeClient()
    vectors = passage_embedder(client)(["a", "b"])
    assert len(vectors) == 2 and all(len(v) == 1024 for v in vectors)
    assert vectors[1][0] == 1.0  # order kept
    [call] = client.calls
    assert call["model"] == "llama-text-embed-v2"
    assert call["parameters"] == {"input_type": "passage", "dimension": 1024, "truncate": "NONE"}


def test_query_embedder_uses_query_type():
    client = FakeClient()
    query_embedder(client)(["How do I reset my password?"])
    assert client.calls[0]["parameters"]["input_type"] == "query"


def test_unknown_input_type_is_refused():
    with pytest.raises(ValueError, match="input_type"):
        make_embedder(FakeClient(), "document")


def test_empty_and_oversized_requests_are_refused():
    embed = passage_embedder(FakeClient())
    with pytest.raises(ValueError, match="nothing"):
        embed([])
    with pytest.raises(ValueError, match="at most 96"):
        embed(["x"] * 97)


def test_wrong_dimension_is_caught():
    with pytest.raises(ValueError, match="expected 1024"):
        passage_embedder(FakeClient(dimension=768))(["a"])


def test_missing_vector_is_caught():
    with pytest.raises(ValueError, match="1 vectors for 2 texts"):
        passage_embedder(FakeClient(drop_one=True))(["a", "b"])
