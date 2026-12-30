"""Remember search results for a while (Module 06 of the assignment, docs/rerank.md).

The same search again costs no Pinecone request and no rerank request (500 free ones a month).
A result is found again only if everything that could change it is the same:
- the query (case, spaces and marks at the end do not matter);
- the filters and how many results were asked for;
- the documents: one changed letter in data/kb gives a new corpus version;
- the scope: who may see the result. All our documents are for everyone.

Tickets never get here: only the search of the knowledge base uses this class.
"""

import hashlib
import time
from collections.abc import Callable

from src import config
from src.router import normalize
from src.tools.search_knowledge_base import SearchFilters, SearchResult

EVERYONE = "everyone"


def corpus_version() -> str:
    """A fingerprint of all documents and the chunk settings. Read again every time: 32 small files."""
    digest = hashlib.sha256(f"{config.CHUNK_SIZE_TOKENS}/{config.CHUNK_OVERLAP_TOKENS}".encode())
    for path in sorted(config.KB_DIR.glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class SearchCache:
    """In memory, for one hour."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        version: Callable[[], str] = corpus_version,
    ):
        self.clock = clock
        self.version = version
        self.saved: dict[tuple, tuple[SearchResult, float]] = {}

    def key(self, query: str, filters: SearchFilters | None, scope: str) -> tuple:
        filters = filters or SearchFilters()
        return (
            normalize(query),
            filters.model_dump_json(),
            config.SEARCH_TOP_K,
            config.PINECONE_NAMESPACE,
            self.version(),
            scope,
        )

    def get(
        self, query: str, filters: SearchFilters | None = None, scope: str = EVERYONE
    ) -> SearchResult | None:
        result, saved_at = self.saved.get(self.key(query, filters, scope), (None, 0.0))
        if result and self.clock() - saved_at < config.CACHE_SECONDS:
            return result
        return None

    def put(
        self,
        query: str,
        result: SearchResult,
        filters: SearchFilters | None = None,
        scope: str = EVERYONE,
    ) -> None:
        if result.rerank_error or not result.hits:
            return  # a weaker or empty result must not stay for an hour
        if len(self.saved) >= config.CACHE_MAX_SEARCHES:
            self.saved.clear()  # simple, and rare
        self.saved[self.key(query, filters, scope)] = (result, self.clock())
