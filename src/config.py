"""All project settings in one place.

Keys come from the environment (.env), never from this file.
"""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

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

# Upload to Pinecone (Step 2). The embedding model and index settings are chosen in Step 3.
PINECONE_INDEX_NAME = "smartdesk-kb"
# Two separate namespaces in the same index (Step 2 of the plan):
#   dev  - the working copy: the app searches it, dev questions are tuned on it
#   test - a sandbox for integration tests and experiments (e.g. chunk size 300);
#          it can be refilled at any time without touching the app's data
PINECONE_NAMESPACES = ("dev", "test")
PINECONE_NAMESPACE = "dev"  # default for the app and for scripts/ingest.py
UPSERT_BATCH_SIZE = 100  # chunks per embed + upsert request
FETCH_BATCH_SIZE = 100  # ids per fetch request when reading stored hashes
PINECONE_TIMEOUT_SECONDS = 30.0


class Secrets(BaseSettings):
    """API keys, read from the environment or the local .env file."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    pinecone_api_key: SecretStr = SecretStr("")


def validate_namespace(namespace: str) -> str:
    """Only dev and test are allowed; the empty default namespace is not."""
    if namespace not in PINECONE_NAMESPACES:
        allowed = ", ".join(PINECONE_NAMESPACES)
        raise ValueError(f"namespace '{namespace}' is not allowed; use one of: {allowed}")
    return namespace


def get_secrets() -> Secrets:
    return Secrets()
