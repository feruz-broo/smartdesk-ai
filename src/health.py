"""Can the app reach its services? Free: no tokens, no rerank request (Step 18)."""

import time

from pinecone.errors import PineconeError

from src import config
from src.providers import open_providers
from src.providers.base import Health
from src.retrieval.pinecone_store import open_client, open_index


def check_pinecone() -> Health:
    start, problem = time.perf_counter(), ""
    try:
        index = open_index(open_client(timeout=config.HEALTH_TIMEOUT_SECONDS))
        found = index.fetch(
            ids=[config.HEALTH_CHUNK_ID],
            namespace=config.PINECONE_NAMESPACE,
            timeout=config.HEALTH_TIMEOUT_SECONDS,
        )
        if not found.vectors:
            problem = "the knowledge base is empty"
    except (RuntimeError, PineconeError, OSError) as error:
        problem = type(error).__name__  # only the type: the text may contain request data
    return Health("pinecone", not problem, time.perf_counter() - start, problem)


def check_services() -> list[Health]:
    results = [check_pinecone(), *(p.health() for p in open_providers().values())]
    if all(health.provider != "qwen" for health in results):
        results.append(Health("qwen", False, 0.0, "switched off, DeepSeek answers instead"))
    return results
