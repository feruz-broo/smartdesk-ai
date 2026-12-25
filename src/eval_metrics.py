"""Retrieval metrics for the evaluation (Steps 6c and 20).

- Recall@k: share of the relevant chunks that are in the first k results.
  Example: relevant {A, B}, top 5 contains A only -> 0.5.
- MRR@k (mean reciprocal rank): 1 / place of the first relevant chunk,
  0 if none in the first k. Place 1 -> 1.0, place 2 -> 0.5, place 4 -> 0.25.
Both are averaged over the cases that have relevant chunks.
"""


def recall_at_k(ranking: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        raise ValueError("recall needs at least one relevant chunk")
    found = set(ranking[:k]) & set(relevant)
    return len(found) / len(set(relevant))


def reciprocal_rank_at_k(ranking: list[str], relevant: list[str], k: int) -> float:
    for place, chunk_id in enumerate(ranking[:k], start=1):
        if chunk_id in relevant:
            return 1 / place
    return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
