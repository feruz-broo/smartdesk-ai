"""Rerank: a second, more careful look at the candidates (Step 7).

Search compares ready-made vectors or words, so it is fast but rough. A
reranker (cross-encoder) reads the question and one chunk TOGETHER and gives
the pair a relevance score from 0 to 1. That is slower, so it only sees the
~20 candidates that search already found.

Model: Pinecone's hosted bge-reranker-v2-m3 (settings in src/config.py).
For experiments the same model can run on our own computer: set RERANK_LOCAL_URL.
"""

import math
from collections.abc import Callable
from functools import lru_cache

import httpx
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


class LocalRerankUnavailable(Exception):
    """The rerank server on our computer is not running or did not answer in time."""


# Temporary problems: monthly or per-minute limit reached, service down, no
# answer in time. Search then keeps the hybrid order. Other errors (wrong key,
# wrong model name) are mistakes in our setup and must stay visible.
RERANK_UNAVAILABLE = (
    RateLimitError,
    ServiceError,
    PineconeConnectionError,
    PineconeTimeoutError,
    LocalRerankUnavailable,
)


def checked(ranked: list[tuple[int, float]], count: int) -> list[tuple[int, float]]:
    """Every text exactly once, best first."""
    if sorted(i for i, _ in ranked) != list(range(count)):
        raise ValueError(f"reranker did not return each of the {count} texts once")
    return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))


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
        return checked([(item.index, item.score) for item in response.data], len(texts))

    return rerank


def make_local_reranker(client: httpx.Client) -> Reranker:
    """The same model in llama-server on our computer (scripts/local_rerank.py)."""

    def rerank(query: str, texts: list[str]) -> list[tuple[int, float]]:
        try:
            response = client.post("/v1/rerank", json={"query": query, "documents": texts})
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise LocalRerankUnavailable(type(error).__name__) from error
        # llama-server gives raw scores (about -11 to 11). Pinecone gives 0 to 1, and
        # EVIDENCE_MIN_SCORE needs that scale, so we do the same conversion (sigmoid).
        return checked(
            [
                (item["index"], 1 / (1 + math.exp(-item["relevance_score"])))
                for item in response.json()["results"]
            ],
            len(texts),
        )

    return rerank


def rerank_name() -> str:
    """For traces and exam results: which reranker gave the scores."""
    where = " (local)" if config.get_secrets().rerank_local_url else ""
    return config.RERANK_MODEL + where


@lru_cache(maxsize=1)  # one connection for all questions
def default_reranker() -> Reranker:
    """Real reranker with a short timeout and one retry: a chat user is waiting."""
    local_url = config.get_secrets().rerank_local_url
    if local_url:
        return make_local_reranker(
            httpx.Client(base_url=local_url, timeout=config.RERANK_TIMEOUT_SECONDS)
        )
    client = open_client(
        timeout=config.RERANK_TIMEOUT_SECONDS,
        retry_config=RetryConfig(max_retries=config.RERANK_MAX_RETRIES, max_wait=2.0),
    )
    return make_reranker(client)
