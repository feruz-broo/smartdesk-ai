"""Compare chunk sizes 300 and 500 on the 10 DEV cases only (Step 2b quality).

Needs both sizes in Pinecone (free query embeddings only):
    500 in namespace dev  (python scripts/ingest.py --upload)
    300 in namespace test (python scripts/ingest.py --chunk-size 300 --namespace test --upload)
Run from the project root:
    python scripts/eval_chunk_sizes.py [--csv evals/results/chunk_sizes_dev.csv]

Chunk IDs differ between sizes (KB-VPN-002#001 at 500 is not the same text
at 300), so relevance is checked by DOCUMENT: a result counts if its chunk
comes from a document that holds the answer. Metrics use the chunk list as
the LLM would get it:
    Recall@5  share of relevant documents among the first 5 chunks
    MRR@10    1 / place of the first chunk from a relevant document
    tokens@5  tokens in the first 5 chunks = what one answer sends to the LLM

Choice rule, fixed before the run: higher Recall@5, then higher MRR@10;
on a tie keep 500 (the size already in use).
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.eval_cases import load_cases
from src.eval_metrics import mean, recall_at_k, reciprocal_rank_at_k
from src.retrieval.chunking import count_tokens, read_document
from src.retrieval.metadata import build_records
from src.retrieval.sparse import BM25Index
from src.tools.search_knowledge_base import search_knowledge_base, search_knowledge_base_hybrid

SIZES = {500: "dev", 300: "test"}  # chunk size -> Pinecone namespace that holds it


def records_for(size: int):
    records = []
    for path in sorted(config.KB_DIR.glob("*.md")):
        records.extend(build_records(read_document(path), size, config.overlap_for(size)))
    return records


def doc_of(chunk_id: str) -> str:
    return chunk_id.split("#")[0]


def score(results: list[tuple[list[str], set[str]]], tokens: dict[str, int]) -> dict:
    recalls, rrs, token_counts = [], [], []
    for chunk_ids, relevant_docs in results:
        docs = [doc_of(c) for c in chunk_ids]
        recalls.append(recall_at_k(docs, sorted(relevant_docs), 5))
        rrs.append(reciprocal_rank_at_k(docs, sorted(relevant_docs), 10))
        token_counts.append(sum(tokens[c] for c in chunk_ids[:5]))
    return {"recall@5": mean(recalls), "mrr@10": mean(rrs), "tokens@5": mean(token_counts)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, help="write the table to this CSV file")
    args = parser.parse_args()

    cases = [c for c in load_cases("dev") if c.relevant_chunk_ids]
    print(f"DEV cases with relevant chunks: {len(cases)} (held-out cases are not loaded)\n")

    rows = []
    for size, namespace in SIZES.items():
        records = records_for(size)
        tokens = {r.id: count_tokens(r.text) for r in records}
        bm25 = BM25Index(records)
        dense_results, hybrid_results = [], []
        for case in cases:
            relevant_docs = {doc_of(c) for c in case.relevant_chunk_ids}
            try:
                dense = search_knowledge_base(case.search_query, top_k=10, namespace=namespace)
                hybrid = search_knowledge_base_hybrid(
                    case.search_query, top_k=10, namespace=namespace, sparse_index=bm25
                )
            except RuntimeError as error:
                sys.exit(f"Cannot search: {error}")
            missing = set(dense.citation_ids) - set(tokens)
            if missing:
                sys.exit(f"Namespace '{namespace}' holds chunks of another size: {missing}")
            dense_results.append((dense.citation_ids, relevant_docs))
            hybrid_results.append((hybrid.citation_ids, relevant_docs))
        for mode, results in (("dense", dense_results), ("hybrid", hybrid_results)):
            rows.append(
                {"size": size, "chunks": len(records), "mode": mode, **score(results, tokens)}
            )

    print(f"{'size':>4} {'chunks':>6} {'mode':>6} {'Recall@5':>9} {'MRR@10':>7} {'tokens@5':>9}")
    for r in rows:
        print(
            f"{r['size']:>4} {r['chunks']:>6} {r['mode']:>6} "
            f"{r['recall@5']:>9.3f} {r['mrr@10']:>7.3f} {r['tokens@5']:>9.0f}"
        )

    hybrid = {r["size"]: r for r in rows if r["mode"] == "hybrid"}
    key = {s: (r["recall@5"], r["mrr@10"]) for s, r in hybrid.items()}
    chosen = 300 if key[300] > key[500] else 500
    print(f"\nChosen by the rule (hybrid, as the app searches): {chosen}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(
                ["chunk_size", "chunks", "mode", "recall_at_5", "mrr_at_10", "tokens_at_5"]
            )
            for r in rows:
                writer.writerow(
                    [
                        r["size"],
                        r["chunks"],
                        r["mode"],
                        f"{r['recall@5']:.3f}",
                        f"{r['mrr@10']:.3f}",
                        f"{r['tokens@5']:.0f}",
                    ]
                )
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
