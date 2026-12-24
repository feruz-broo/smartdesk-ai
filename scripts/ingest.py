"""Ingest the knowledge base.

Now: read -> normalize -> split into chunks -> attach metadata, then print
statistics. With --plan, also compare with Pinecone (read only): which chunks
are new, changed, unchanged or stale. The upload itself (src/retrieval/sync.py)
is switched on in Step 3, once the embedding model is chosen.

Run from the project root:
    python scripts/ingest.py
    python scripts/ingest.py --chunk-size 300          (overlap = 12% of the size)
    python scripts/ingest.py --show KB-VPN-002          (print one document's chunks and metadata)
    python scripts/ingest.py --plan --namespace dev     (dev or test; needs PINECONE_API_KEY and the index)
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

# Let this script import the src package when run as `python scripts/ingest.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.retrieval.chunking import count_tokens, read_document, validate_chunk_settings
from src.retrieval.metadata import build_records
from src.retrieval.sync import plan_sync


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE_TOKENS)
    parser.add_argument("--overlap", type=int, help="tokens; default: 12%% of the chunk size")
    parser.add_argument("--show", metavar="DOC_ID", help="print the chunks of one document")
    parser.add_argument("--plan", action="store_true", help="compare with Pinecone, change nothing")
    parser.add_argument(
        "--namespace", default=config.PINECONE_NAMESPACE, choices=config.PINECONE_NAMESPACES
    )
    args = parser.parse_args()
    if args.overlap is None:
        args.overlap = config.overlap_for(args.chunk_size)
    try:
        validate_chunk_settings(args.chunk_size, args.overlap)
    except ValueError as error:
        parser.error(str(error))

    records = []
    paths = sorted(config.KB_DIR.glob("*.md"))
    for path in paths:
        records.extend(build_records(read_document(path), args.chunk_size, args.overlap))

    sizes = [count_tokens(r.text) for r in records]
    print(f"Chunk size {args.chunk_size} tokens, overlap {args.overlap}")
    print(f"Documents: {len(paths)}  Chunks: {len(records)}")
    print(
        f"Tokens per chunk: min {min(sizes)}, median {statistics.median(sizes):g}, max {max(sizes)}"
    )
    print(
        f"Documents in more than one chunk: {len({r.metadata.doc_id for r in records if not r.id.endswith('#000')})}"
    )

    if args.show:
        for record in (r for r in records if r.metadata.doc_id == args.show):
            print(f"\n--- {record.id} ---")
            print(record.text)
            print(json.dumps(record.metadata.model_dump(), indent=2, ensure_ascii=False))

    if args.plan:
        try:
            show_plan(records, args.namespace)
        except RuntimeError as error:
            sys.exit(f"Cannot compare with Pinecone: {error}")


def show_plan(records, namespace: str) -> None:
    from src.retrieval.pinecone_store import PineconeStore, open_index

    plan = plan_sync(records, PineconeStore(open_index()).existing_hashes(namespace))
    print(f"\nPinecone namespace '{namespace}': {plan.summary()}")
    for label, ids in [
        ("new", [r.id for r in plan.new]),
        ("changed", [r.id for r in plan.changed]),
        ("stale", plan.stale),
    ]:
        if ids:
            print(f"  {label}: {', '.join(ids)}")


if __name__ == "__main__":
    main()
