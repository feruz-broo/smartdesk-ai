"""Rerank: a second, more careful look at the candidates (Step 7).

Search compares ready-made vectors or words, so it is fast but rough. A
reranker (cross-encoder) reads the question and one chunk TOGETHER and gives
the pair a relevance score from 0 to 1. That is slower, so it only sees the
~20 candidates that search already found.

Model: Pinecone's hosted bge-reranker-v2-m3 (settings in src/config.py).
"""

from collections.abc import Callable
from functools import lru_cache

from pinecone import RetryConfig
from pinecone.errors import (
    PineconeConnectionError,
    PineconeTimeoutError,
    RateLimitError,
    ServiceError,
)

from src import config
from src.retrieval.pinecone_store import open_client

# Takes (question, texts); returns (position in texts, score), best first.
Reranker = Callable[[str, list[str]], list[tuple[int, float]]]

# Temporary problems: monthly or per-minute limit reached, service down, no
# answer in time. Search then keeps the hybrid order. Other errors (wrong key,
# wrong model name) are mistakes in our setup and must stay visible.
RERANK_UNAVAILABLE = (
    RateLimitError,
    ServiceError,
    PineconeConnectionError,
    PineconeTimeoutError,
)


def make_reranker(client) -> Reranker:
    """Build a rerank function. `client` is a pinecone.Pinecone (or a fake in tests)."""

    def rerank(query: str, texts: list[str]) -> list[tuple[int, float]]:
        response = client.inference.rerank(
            model=config.RERANK_MODEL,
            query=query,
            documents=texts,
            return_documents=False,  # we already hold the texts
            parameters={"truncate": config.RERANK_TRUNCATE},
        )
        ranked = [(item.index, item.score) for item in response.data]
        if sorted(i for i, _ in ranked) != list(range(len(texts))):
            raise ValueError(f"reranker did not return each of the {len(texts)} texts once")
        return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))

    return rerank


@lru_cache(maxsize=1)  # one connection for all questions
def default_reranker() -> Reranker:
    """Real reranker with a short timeout and one retry: a chat user is waiting."""
    client = open_client(
        timeout=config.RERANK_TIMEOUT_SECONDS,
        retry_config=RetryConfig(max_retries=config.RERANK_MAX_RETRIES, max_wait=2.0),
    )
    return make_reranker(client)
