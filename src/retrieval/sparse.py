"""Sparse (lexical) search with BM25.

Dense search (Pinecone) finds chunks with a similar *meaning*. It can mix up
"VPN-403" and "SW-403": for an embedding they look almost the same.
BM25 counts *exact words*, so an error code in the question finds the chunk
that contains exactly that code.

How BM25 scores one chunk for a question:
- for each question word that is in the chunk:
  - rare words count more than common ones (IDF: "vpn-403" > "error");
  - more repeats of the word count more, but each extra repeat adds less (k1);
  - long chunks are penalized a little, so they do not win just by size (b);
- the chunk's score is the sum over the question words; 0 = no shared words.

The index is built in memory from the same chunks that are uploaded to
Pinecone (same chunk IDs), so it costs nothing and needs no API key.
If data/kb changes, run scripts/ingest.py --upload so that both stay equal.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from src import config
from src.retrieval.chunking import read_document
from src.retrieval.metadata import ChunkRecord, build_records

# A word: letters/digits, optionally joined by - _ . (keeps "vpn-403", "0x80070005", "2.4").
WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
PART_RE = re.compile(r"[-_.]")

# Very common English words: they match almost every chunk and only add noise.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase words for BM25.

    A joined word is kept whole and also split into parts:
    "VPN-403" -> ["vpn-403", "vpn", "403"]. The whole code gives the exact
    match; the parts still match a question that says "VPN error 403".
    """
    tokens = []
    for word in WORD_RE.findall(text.lower()):
        parts = PART_RE.split(word)
        candidates = [word, *parts] if len(parts) > 1 else [word]
        tokens.extend(t for t in candidates if t not in STOPWORDS)
    return tokens


@dataclass
class SparseHit:
    record: ChunkRecord
    score: float  # BM25 score, higher = better; not comparable with cosine scores


class BM25Index:
    """BM25 over a fixed list of chunks."""

    def __init__(
        self, records: list[ChunkRecord], k1: float = config.BM25_K1, b: float = config.BM25_B
    ) -> None:
        if not records:
            raise ValueError("BM25 needs at least one chunk")
        self.records = records
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(r.text)) for r in records]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.avg_length = sum(self.lengths) / len(records)
        # Document frequency: in how many chunks each word appears.
        doc_freq = Counter(word for counts in self.term_counts for word in counts)
        n = len(records)
        # The "+1 inside log" form of IDF is never negative.
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def score(self, query_tokens: list[str], i: int) -> float:
        counts, length = self.term_counts[i], self.lengths[i]
        total = 0.0
        for word in set(query_tokens):
            tf = counts.get(word, 0)
            if tf == 0:
                continue
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            total += self.idf[word] * tf * (self.k1 + 1) / (tf + norm)
        return total

    def search(
        self,
        query: str,
        top_k: int,
        filters: dict | None = None,
        exclude_doc_ids: list[str] | None = None,
    ) -> list[SparseHit]:
        """Best chunks first. `filters`: {"category": "vpn", ...}, exact match on metadata.

        Chunks of the documents in `exclude_doc_ids` are skipped. Chunks with score 0 (no shared words) are not returned.
        """
        query_tokens = tokenize(query)
        filters = {k: v for k, v in (filters or {}).items() if v is not None}
        hits = []
        for i, record in enumerate(self.records):
            metadata = record.metadata.model_dump()
            if metadata["doc_id"] in (exclude_doc_ids or ()):
                continue
            if any(metadata.get(k) != v for k, v in filters.items()):
                continue
            score = self.score(query_tokens, i)
            if score > 0:
                hits.append(SparseHit(record, score))
        hits.sort(key=lambda h: (-h.score, h.record.id))  # ties: stable order by chunk ID
        return hits[:top_k]


def load_kb_records() -> list[ChunkRecord]:
    """All chunks of data/kb with the current chunk settings (same as the upload)."""
    records = []
    for path in sorted(config.KB_DIR.glob("*.md")):
        records.extend(build_records(read_document(path)))
    return records


@lru_cache(maxsize=1)
def default_index() -> BM25Index:
    """The BM25 index of data/kb, built once per process (33 chunks: milliseconds)."""
    return BM25Index(load_kb_records())
