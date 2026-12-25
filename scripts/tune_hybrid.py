"""Tune the hybrid search weights on the 10 DEV cases only (Step 6c).

Run from the project root (needs PINECONE_API_KEY; one free query embedding per case):
    python scripts/tune_hybrid.py [--csv evals/results/hybrid_weights_dev.csv]

What it does:
1. Loads ONLY evals/dev_cases.yaml (held-out cases are never read here).
2. For every dev case with relevant chunks: one dense search (Pinecone) and
   one BM25 search, 20 candidates each. Done once; the weights only change the merge.
3. Merges the two lists with RRF for each weight pair and measures
   Recall@5 and MRR@10.
4. Picks the winner by a rule fixed before looking at the results:
   highest Recall@5, then highest MRR@10; on a tie the default 1.0 / 1.0 is kept
   (with so few cases, a different weight that is only "as good" is not evidence).
   If the default is not among the tied pairs, the tied pair closest to the
   default is taken (change as little as possible). This last sentence was added
   after the first run, when that situation happened (see docs/hybrid_search.md).
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.eval_cases import load_cases
from src.eval_metrics import mean, recall_at_k, reciprocal_rank_at_k
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.sparse import default_index
from src.tools.search_knowledge_base import search_knowledge_base

# (dense weight, sparse weight). (1, 0) = dense only, (0, 1) = BM25 only.
WEIGHT_GRID = [
    (1.0, 0.0),
    (0.0, 1.0),
    (1.0, 0.25),
    (1.0, 0.5),
    (1.0, 0.75),
    (1.0, 1.0),
    (0.75, 1.0),
    (0.5, 1.0),
    (0.25, 1.0),
]
DEFAULT = (1.0, 1.0)  # starting point before tuning: both searches count the same


def evaluate(rankings: dict[str, tuple[list[str], list[str]]], cases, weights) -> dict:
    recalls, mrrs, per_case = [], [], {}
    for case in cases:
        dense, sparse = rankings[case.id]
        if weights[1] == 0:
            merged = dense
        elif weights[0] == 0:
            merged = sparse
        else:
            merged = [cid for cid, _ in reciprocal_rank_fusion([dense, sparse], list(weights))]
        recall = recall_at_k(merged, case.relevant_chunk_ids, 5)
        rr = reciprocal_rank_at_k(merged, case.relevant_chunk_ids, 10)
        recalls.append(recall)
        mrrs.append(rr)
        per_case[case.id] = (recall, rr, merged[:5])
    return {"recall@5": mean(recalls), "mrr@10": mean(mrrs), "per_case": per_case}


def choose(results: dict) -> tuple[float, float]:
    best = max(results.values(), key=lambda r: (r["recall@5"], r["mrr@10"]))
    key = (best["recall@5"], best["mrr@10"])
    tied = [w for w, r in results.items() if (r["recall@5"], r["mrr@10"]) == key]
    distance = lambda w: abs(w[0] - DEFAULT[0]) + abs(w[1] - DEFAULT[1])
    return min(tied, key=distance)  # the default itself has distance 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, help="write the table to this CSV file")
    args = parser.parse_args()

    cases = [c for c in load_cases("dev") if c.relevant_chunk_ids]
    print(f"DEV cases with relevant chunks: {len(cases)} (held-out cases are not loaded)")

    sparse_index = default_index()
    rankings = {}
    for case in cases:
        try:
            dense = search_knowledge_base(case.search_query, top_k=config.HYBRID_CANDIDATES)
        except RuntimeError as error:
            sys.exit(f"Cannot search: {error}")
        sparse = sparse_index.search(case.search_query, config.HYBRID_CANDIDATES)
        rankings[case.id] = (dense.citation_ids, [h.record.id for h in sparse])

    results = {w: evaluate(rankings, cases, w) for w in WEIGHT_GRID}
    chosen = choose(results)

    print(f"\n{'dense':>6} {'sparse':>6} {'Recall@5':>9} {'MRR@10':>7}")
    for (dw, sw), r in results.items():
        mark = "  <- chosen" if (dw, sw) == chosen else ""
        print(f"{dw:>6} {sw:>6} {r['recall@5']:>9.3f} {r['mrr@10']:>7.3f}{mark}")

    print(f"\nPer case with the chosen weights {chosen}:")
    for case_id, (recall, rr, top) in results[chosen]["per_case"].items():
        print(f"  {case_id}: Recall@5 {recall:.2f}  RR {rr:.2f}  top 5: {', '.join(top)}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["dense_weight", "sparse_weight", "recall_at_5", "mrr_at_10", "chosen"])
            for (dw, sw), r in results.items():
                writer.writerow(
                    [dw, sw, f"{r['recall@5']:.3f}", f"{r['mrr@10']:.3f}", (dw, sw) == chosen]
                )
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
