"""All project settings in one place.

Keys come from the environment (.env), never from this file.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "kb"

# Chunking (Step 2). Token counts use the tiktoken encoding below.
# It is an approximation: Qwen and DeepSeek have their own tokenizers.
TOKENIZER = "cl100k_base"

# Allowed range from the plan: chunk size 300-600 tokens, overlap 10-15%.
CHUNK_SIZE_MIN = 300
CHUNK_SIZE_MAX = 600
CHUNK_OVERLAP_MIN_RATIO = 0.10
CHUNK_OVERLAP_MAX_RATIO = 0.15
CHUNK_OVERLAP_RATIO = 0.12

# The two settings compared in Step 2 (scripts/compare_chunking.py).
CHUNK_SIZES_TO_COMPARE = (300, 500)

# Current choice. Provisional: confirm with retrieval quality (Recall@5) in Step 3.
CHUNK_SIZE_TOKENS = 500


def overlap_for(chunk_size: int) -> int:
    """Overlap in tokens for a chunk size: CHUNK_OVERLAP_RATIO of it."""
    return round(chunk_size * CHUNK_OVERLAP_RATIO)


CHUNK_OVERLAP_TOKENS = overlap_for(CHUNK_SIZE_TOKENS)  # 60
