"""Ingest the knowledge base.

Now: read -> normalize -> split into chunks -> attach metadata, then print
statistics. Upload to Pinecone is added later in Step 2.

Run from the project root:
    python scripts/ingest.py
    python scripts/ingest.py --chunk-size 300          (overlap = 12% of the size)
    python scripts/ingest.py --show KB-VPN-002          (print one document's chunks and metadata)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE_TOKENS)
    parser.add_argument("--overlap", type=int, help="tokens; default: 12%% of the chunk size")
    parser.add_argument("--show", metavar="DOC_ID", help="print the chunks of one document")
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


if __name__ == "__main__":
    main()
