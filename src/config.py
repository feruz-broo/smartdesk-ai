"""All project settings in one place.

Keys come from the environment (.env), never from this file.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "kb"

# Chunking (Step 2). Token counts use the tiktoken encoding below.
# It is an approximation: Qwen and DeepSeek have their own tokenizers.
TOKENIZER = "cl100k_base"
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 60  # 12% of the chunk size
