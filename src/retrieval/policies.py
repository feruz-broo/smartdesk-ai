"""Put the current policy next to an older document (an outdated line inside it).

A FAQ can be "current" and still repeat a number from an old policy: KB-PWD-005
(2024) says a lock lasts 15 minutes, the password policy of 2025 says 30.
Leaving out replaced documents does not help here, and the LLM cannot notice
the conflict if it sees only the FAQ.

The rule uses only metadata: a found document that is older than the current
policy of its category may be out of date, so the policy is given to the LLM
too. The answer prompt says that the later effective_date wins.
"""

from functools import lru_cache

from src import config
from src.retrieval.chunking import read_document
from src.tools.search_knowledge_base import SearchHit, search_knowledge_base_sparse


@lru_cache(maxsize=1)
def current_policies() -> tuple[dict, ...]:
    """Metadata of the current documents that replaced an older version."""
    documents = [read_document(path).metadata for path in sorted(config.KB_DIR.glob("*.md"))]
    return tuple(m for m in documents if m.get("supersedes") and m.get("status") == "current")


def with_current_policy(hits: list[SearchHit]) -> list[SearchHit]:
    """The hits plus the missing policies of their categories, at most ANSWER_MAX_WITH_POLICY.

    If there is no room, the least relevant hits at the end give up their place.
    The policy text is read from data/kb with the local BM25 search: free, no network.
    """
    found = {hit.doc_id for hit in hits}
    extra = []
    for policy in current_policies():
        older = [
            hit
            for hit in hits
            if hit.category == policy["category"]
            and hit.effective_date < str(policy["effective_date"])  # ISO dates
        ]
        if older and policy["doc_id"] not in found:
            query = older[0].text[: config.SEARCH_MAX_QUERY_CHARS]
            result = search_knowledge_base_sparse(query, {"doc_id": policy["doc_id"]}, 1)
            extra.extend((older[0].rank, hit) for hit in result.hits)
    if not extra:
        return hits
    extra.sort(key=lambda pair: pair[0])  # the policy of the most relevant older document first
    policies = [hit for _, hit in extra[: config.ANSWER_MAX_POLICIES]]
    kept = hits[: config.ANSWER_MAX_WITH_POLICY - len(policies)]
    return [
        hit.model_copy(update={"rank": rank})
        for rank, hit in enumerate([*kept, *policies], start=1)
    ]
