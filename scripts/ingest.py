"""Ingest the knowledge base.

Now (Step 2, part 1): read -> normalize -> split by headings -> split by tokens,
then print chunk statistics. Upload to Pinecone is added later in Step 2.

Run from the project root:
    python scripts/ingest.py
    python scripts/ingest.py --chunk-size 300          (overlap = 12% of the size)
    python scripts/ingest.py --show KB-VPN-002          (print one document's chunks)
"""

import argparse
import statistics
import sys
from pathlib import Path

# Let this script import the src package when run as `python scripts/ingest.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.retrieval.chunking import chunk_document, read_document, validate_chunk_settings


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

    chunks = []
    paths = sorted(config.KB_DIR.glob("*.md"))
    for path in paths:
        chunks.extend(chunk_document(read_document(path), args.chunk_size, args.overlap))

    sizes = [c.token_count for c in chunks]
    print(f"Chunk size {args.chunk_size} tokens, overlap {args.overlap}")
    print(f"Documents: {len(paths)}  Chunks: {len(chunks)}")
    print(
        f"Tokens per chunk: min {min(sizes)}, median {statistics.median(sizes):g}, max {max(sizes)}"
    )
    print(
        f"Documents in more than one chunk: {len({c.doc_id for c in chunks if c.chunk_index > 0})}"
    )

    if args.show:
        for c in (c for c in chunks if c.doc_id == args.show):
            print(f"\n--- {c.doc_id} #{c.chunk_index} [{c.section}] {c.token_count} tokens ---")
            print(c.text)


if __name__ == "__main__":
    main()
