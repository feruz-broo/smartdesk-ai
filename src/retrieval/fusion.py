"""Reciprocal rank fusion (RRF): merge several ranked lists into one.

Dense scores (cosine, about 0.1-0.5) and BM25 scores (about 1-15) are on
different scales, so they cannot simply be added. RRF uses only the *place*
in each list:

    score(chunk) = sum over lists of  weight / (k + rank)

rank 1 is the best place. A chunk found by both searches gets two parts and
usually wins; a chunk missing from a list gets nothing from it.
k (60) makes the difference between places 1, 2, 3 ... smooth, so one list
cannot dominate just because it put a chunk first.
"""

from src import config


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    weights: list[float] | None = None,
    k: int = config.RRF_K,
) -> list[tuple[str, float]]:
    """IDs from best to worst with their RRF score. Each ranking: IDs best first."""
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank)
    # Ties: stable order by ID, so the same input always gives the same output.
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
