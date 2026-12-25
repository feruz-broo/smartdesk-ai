"""Clean the candidates before the reranker sees them (Step 7).

1. outdated_doc_ids: documents that were replaced (status superseded or
   obsolete in data/kb). The search leaves them out, so an old rule cannot
   compete with the new one.
2. drop_duplicates: the same text found twice takes a place that another
   useful chunk could have.

The status is read from the files because it is not in the Pinecone metadata;
adding it there would mean embedding and uploading every chunk again.
"""

import re
from functools import lru_cache

from src import config
from src.retrieval.chunking import read_document


@lru_cache(maxsize=1)
def outdated_doc_ids() -> tuple[str, ...]:
    """IDs of all documents in data/kb whose status is not "current"."""
    documents = [read_document(path) for path in sorted(config.KB_DIR.glob("*.md"))]
    return tuple(
        doc.metadata["doc_id"] for doc in documents if doc.metadata.get("status") != "current"
    )


def text_key(text: str) -> str:
    """Text without its "# Title" line, case, punctuation and extra spaces.

    Numbers and words stay, so "10 GB" and "50 GB" are never "the same".
    """
    body = re.sub(r"\A# .*\n", "", text)
    return " ".join(re.findall(r"\w+", (body.strip() or text).lower()))


def drop_duplicates(hits: list) -> list:
    """Keep the first (best placed) hit of each text and number the places again."""
    seen, unique = set(), []
    for hit in hits:
        key = text_key(hit.text)
        if key not in seen:
            seen.add(key)
            unique.append(hit.model_copy(update={"rank": len(unique) + 1}))
    return unique
