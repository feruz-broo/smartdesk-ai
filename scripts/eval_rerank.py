"""Compare dense, hybrid, rerank and rerank + cleanup on the DEV cases only (Step 7).

Run from the project root (needs PINECONE_API_KEY). One run uses 2 rerank requests
per case with relevant chunks (48 now) out of the 500 free ones a month:
    python scripts/eval_rerank.py [--csv evals/results/rerank_dev.csv]

All four see the same questions and the same 500-token chunks in namespace dev.
"cleaned" is the search of the app: no outdated documents, no repeated texts, rerank.
Metrics: Recall@5, MRR@10 (chunk IDs), outdated chunks in the top 5,
and the time of the rerank request.
Rule, fixed before the first run: the app uses rerank if neither Recall@5 nor
MRR@10 is lower than with hybrid. A rerank error stops the script: no fallback here.
Rule for the cleanup, also fixed before its first run: on if Recall@5 is not lower than
with rerank alone.
"""

import argparse
import csv
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.eval_cases import load_cases
from src.eval_metrics import mean, recall_at_k, reciprocal_rank_at_k
from src.retrieval.cleanup import outdated_doc_ids
from src.retrieval.embeddings import query_embedder
from src.retrieval.pinecone_store import open_client, open_index
from src.retrieval.rerank import default_reranker
from src.retrieval.sparse import default_index
from src.tools.search_knowledge_base import (
    rerank_hits,
    search_knowledge_base,
    search_knowledge_base_hybrid,
    search_knowledge_base_reranked,
)

MODES = ("dense", "hybrid", "reranked", "cleaned")
WORKERS = 4  # cases at the same time; stays far below 60 rerank requests a minute


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, help="write one row per case and mode")
    args = parser.parse_args()

    cases = [c for c in load_cases("dev") if c.relevant_chunk_ids]
    print(f"DEV cases with relevant chunks: {len(cases)} (held-out cases are not loaded)\n")

    # One shared connection: opening it again for every search is slow.
    client = open_client()
    shared = {"index": open_index(client), "embed_query": query_embedder(client)}
    rerank = default_reranker()
    default_index()  # build BM25 once, before the threads start

    def run(case) -> tuple[dict[str, list[str]], float]:
        query = case.search_query
        dense = search_knowledge_base(query, top_k=config.RERANK_CANDIDATES, **shared)
        hybrid = search_knowledge_base_hybrid(query, top_k=config.RERANK_CANDIDATES, **shared)
        start = time.perf_counter()
        reranked = rerank_hits(query, hybrid.hits, rerank)
        seconds = time.perf_counter() - start
        cleaned = search_knowledge_base_reranked(
            query, top_k=config.RERANK_CANDIDATES, rerank=rerank, **shared
        )
        if cleaned.rerank_error:
            raise RuntimeError(f"reranker unavailable: {cleaned.rerank_error}")
        found = {
            "dense": dense.citation_ids,
            "hybrid": hybrid.citation_ids,
            "reranked": [hit.citation_id for hit in reranked],
            "cleaned": cleaned.citation_ids,
        }
        return found, seconds

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(run, cases))  # same order as cases

    rows, seconds = [], [s for _, s in results]
    for case, (found, _) in zip(cases, results, strict=True):
        for mode in MODES:
            recall = recall_at_k(found[mode], case.relevant_chunk_ids, 5)
            rr = reciprocal_rank_at_k(found[mode], case.relevant_chunk_ids, 10)
            rows.append([case.id, mode, f"{recall:.3f}", f"{rr:.3f}", " ".join(found[mode][:5])])
            print(f"{case.id} {mode:>8}  R {recall:.2f}  RR {rr:.2f}  {' '.join(found[mode][:3])}")

    print(f"\n{'mode':>8} {'Recall@5':>9} {'MRR@10':>7} {'outdated in top 5':>18}")
    for mode in MODES:
        own = [r for r in rows if r[1] == mode]
        recall, mrr = mean([float(r[2]) for r in own]), mean([float(r[3]) for r in own])
        old = sum(c.split("#")[0] in outdated_doc_ids() for r in own for c in r[4].split())
        print(f"{mode:>8} {recall:>9.3f} {mrr:>7.3f} {old:>18}")
    print(f"\nRerank request: median {statistics.median(seconds):.2f} s, max {max(seconds):.2f} s")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["case", "mode", "recall_at_5", "rr_at_10", "top_5"])
            writer.writerows(rows)
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
