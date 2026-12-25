"""Try search_knowledge_base from the terminal.

Run from the project root:
    python scripts/search.py "VPN-403 error"                  # reranked (default), as the app
    python scripts/search.py "VPN-403 error" --mode hybrid    # without the reranker
    python scripts/search.py "VPN-403 error" --mode dense     # dense only: needs PINECONE_API_KEY
    python scripts/search.py "printer jam" --category printers --top-k 3
    python scripts/search.py "SW-403" --mode sparse           # BM25: local, free, no key
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.tools.search_knowledge_base import (
    search_knowledge_base,
    search_knowledge_base_hybrid,
    search_knowledge_base_reranked,
    search_knowledge_base_sparse,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--category", choices=config.KB_CATEGORIES)
    parser.add_argument("--doc-id")
    parser.add_argument("--version")
    parser.add_argument(
        "--include-outdated",
        action="store_true",
        help="reranked mode only: also search superseded and obsolete documents",
    )
    parser.add_argument("--top-k", type=int, default=config.SEARCH_TOP_K)
    parser.add_argument(
        "--mode",
        choices=("reranked", "hybrid", "dense", "sparse"),
        default="reranked",
        help="reranked = hybrid + reranker (as the app, 1 of 500 free requests a month); "
        "hybrid = dense + BM25 with RRF; sparse = BM25 only, local",
    )
    parser.add_argument(
        "--namespace", default=config.PINECONE_NAMESPACE, choices=config.PINECONE_NAMESPACES
    )
    args = parser.parse_args()

    filters = {"category": args.category, "doc_id": args.doc_id, "version": args.version}
    filters = {k: v for k, v in filters.items() if v}
    try:
        if args.mode == "sparse":
            result = search_knowledge_base_sparse(args.query, filters, args.top_k)
        elif args.mode == "reranked":
            result = search_knowledge_base_reranked(
                args.query,
                filters,
                args.top_k,
                namespace=args.namespace,
                include_outdated=args.include_outdated,
            )
        elif args.mode == "hybrid":
            result = search_knowledge_base_hybrid(
                args.query, filters, args.top_k, namespace=args.namespace
            )
        else:
            result = search_knowledge_base(
                args.query, filters, args.top_k, namespace=args.namespace
            )
    except RuntimeError as error:
        sys.exit(f"Cannot search: {error}")

    print(
        f"Query: {result.query}  Mode: {result.mode}  "
        f"Namespace: {result.namespace}  Hits: {len(result.hits)}"
    )
    if result.rerank_error:
        print(f"Reranker unavailable ({result.rerank_error}): this is the hybrid order")
    for hit in result.hits:
        print(
            f"\n{hit.rank}. [{hit.citation_id}] score {hit.score:.4f}  {hit.title} (v{hit.version})"
        )
        print(f"   section: {hit.section}")
        print("   " + hit.text[:200].replace("\n", " ") + "...")
    print(f"\nCitation IDs: {', '.join(result.citation_ids)}")


if __name__ == "__main__":
    main()
