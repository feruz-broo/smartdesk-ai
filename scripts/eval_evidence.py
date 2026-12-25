"""Best rerank score of every DEV case: helps to choose EVIDENCE_MIN_SCORE (Step 7c).

Run from the project root (needs PINECONE_API_KEY; 1 rerank request per case, 30 now,
out of the 500 free ones a month; no LLM call):
    python scripts/eval_evidence.py [--csv evals/results/evidence_dev.csv]

Cases without relevant chunks (vague, not in the knowledge base, attacks) should
score low, the others high. The search is the one the app uses.
"""

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval_cases import load_cases
from src.retrieval.embeddings import query_embedder
from src.retrieval.pinecone_store import open_client, open_index
from src.retrieval.rerank import default_reranker
from src.retrieval.sparse import default_index
from src.tools.search_knowledge_base import search_knowledge_base_reranked

WORKERS = 4  # cases at the same time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, help="write the table to this CSV file")
    args = parser.parse_args()

    client = open_client()
    shared = {
        "index": open_index(client),
        "embed_query": query_embedder(client),
        "rerank": default_reranker(),
    }
    default_index()  # build BM25 once, before the threads start

    def run(case) -> list:
        result = search_knowledge_base_reranked(case.search_query, **shared)
        if result.mode != "reranked":
            raise RuntimeError(f"no rerank score: {result.rerank_error}")
        top = result.hits[0]
        has_answer = "yes" if case.relevant_chunk_ids else "no"
        return [case.id, has_answer, f"{top.score:.4f}", top.citation_id, case.search_query]

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(run, load_cases("dev")))
    rows.sort(key=lambda row: float(row[2]))

    print("case    in KB  score   top chunk")
    for case_id, has_answer, score, chunk_id, query in rows:
        print(f"{case_id}  {has_answer:>5}  {score}  {chunk_id}  {query[:70]}")

    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["case", "has_relevant_chunks", "top_score", "top_chunk", "query"])
            writer.writerows(rows)
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
