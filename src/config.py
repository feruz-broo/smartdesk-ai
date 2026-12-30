"""All project settings in one place.

Keys come from the environment (.env), never from this file.
"""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "kb"
EVALS_DIR = ROOT / "evals"  # evaluation cases (Step 19) and results
# The 6 categories used in document metadata (data/manifest.csv).
KB_CATEGORIES = ("vpn", "wifi", "email", "printers", "passwords", "software")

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

# Current choice: 300 and 500 tied on the first 10 dev cases; on 30 cases 300 was
# slightly ahead. Kept at 500 until the re-check after Step 7 (docs/chunk_size_quality.md).
CHUNK_SIZE_TOKENS = 500


def overlap_for(chunk_size: int) -> int:
    """Overlap in tokens for a chunk size: CHUNK_OVERLAP_RATIO of it."""
    return round(chunk_size * CHUNK_OVERLAP_RATIO)


CHUNK_OVERLAP_TOKENS = overlap_for(CHUNK_SIZE_TOKENS)  # 60

# Embedding model (Step 3). Chosen 2026-12-24; values checked with Pinecone's
# get_model("llama-text-embed-v2"): dimensions 384/512/768/1024/2048 (default 1024),
# up to 2048 tokens per text, up to 96 texts per request, metrics cosine/dotproduct.
# Price: free on the Starter plan up to 5M tokens/month; $0.16 per 1M tokens on paid plans.
EMBED_MODEL = "llama-text-embed-v2"
EMBED_DIMENSION = 1024
EMBED_METRIC = "cosine"
EMBED_MAX_TEXTS_PER_REQUEST = 96
# "NONE": a text that is too long raises an error instead of being cut silently.
EMBED_TRUNCATE = "NONE"

# Pinecone index (Step 3). Starter (free) plan: AWS us-east-1 only.
PINECONE_INDEX_NAME = "smartdesk-kb"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
# Two separate namespaces in the same index (Step 2 of the plan):
#   dev  - the working copy: the app searches it, dev questions are tuned on it
#   test - a sandbox for integration tests and experiments (e.g. chunk size 300);
#          it can be refilled at any time without touching the app's data
PINECONE_NAMESPACES = ("dev", "test")
PINECONE_NAMESPACE = "dev"  # default for the app and for scripts/ingest.py
UPSERT_BATCH_SIZE = EMBED_MAX_TEXTS_PER_REQUEST  # chunks per embed + upsert request
FETCH_BATCH_SIZE = 100  # ids per fetch request when reading stored hashes
PINECONE_TIMEOUT_SECONDS = 30.0
PINECONE_CREATE_TIMEOUT_SECONDS = 180  # wait this long for a new index to become ready
# Deletion protection: the index cannot be deleted until this is switched off
# in the Pinecone console (an extra guard on top of "ask twice").
PINECONE_DELETION_PROTECTION = "enabled"

# search_knowledge_base (Step 3). 5 results by default, to match Recall@5;
# up to 25 so that reranking (Step 7) can ask for 15-25 candidates.
SEARCH_TOP_K = 5
SEARCH_MAX_TOP_K = 25
SEARCH_MAX_QUERY_CHARS = 1000

# Sparse / BM25 search (Step 6): exact words and error codes (VPN-403 vs SW-403).
# Built in memory from data/kb, so it is free and needs no key.
# k1 and b are the usual textbook defaults; tune them only on the dev cases.
BM25_K1 = 1.5  # how fast repeats of a word stop adding score
BM25_B = 0.75  # how much long chunks are penalized (0 = not at all, 1 = fully)

# Hybrid search (Step 6b): dense (Pinecone) + sparse (BM25) merged with
# reciprocal rank fusion (RRF): score = sum of weight / (RRF_K + rank).
# k=60 is the value from the original RRF paper and Pinecone's RRF guide.
# Each search returns HYBRID_CANDIDATES chunks before the merge.
# Weights tuned on the first 10 dev cases only (Step 6c, scripts/tune_hybrid.py, 2026-12-25):
# 1.0 / 1.0 put the right chunk 2nd in 2 of 8 cases (BM25 followed common words);
# 1.0 / 0.5 ranked all 8 first and keeps BM25 as a smaller second vote for exact codes.
# On 30 dev cases 1.0 / 0.25 was slightly better; re-check after Step 7 (docs/hybrid_search.md).
RRF_K = 60
HYBRID_CANDIDATES = 20
HYBRID_DENSE_WEIGHT = 1.0
HYBRID_SPARSE_WEIGHT = 0.5

# Rerank (Step 7): the best RERANK_CANDIDATES hybrid results are scored again
# together with the question; only the top ANSWER_MAX_CHUNKS go to the LLM.
# Checked 2026-12-25 (docs.pinecone.io, pinecone.io/pricing, get_model): multilingual,
# 1024 tokens per question + chunk, 100 chunks per request. Starter plan: 500 requests
# a month and 60 a minute, blocked (not billed) above that; $2 per 1,000 on Standard.
RERANK_MODEL = "bge-reranker-v2-m3"
RERANK_CANDIDATES = 20  # the plan says 15-25
# "END": a pair that is too long is cut for scoring only; the LLM still gets the whole chunk.
RERANK_TRUNCATE = "END"
RERANK_TIMEOUT_SECONDS = 10.0
RERANK_MAX_RETRIES = 1

# The same rerank model on our own computer, for experiments when the free Pinecone requests are
# used up (scripts/local_rerank.py, docs/rerank.md). Off unless RERANK_LOCAL_URL is set; the online
# app never uses it. Files checked 2026-12-27 on GitHub and Hugging Face.
RERANK_LOCAL_DIR = Path("D:/smartdesk-rerank")
RERANK_LOCAL_PORT = 8090
RERANK_LOCAL_SERVER_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13731/"
    "llama-b13731-bin-win-vulkan-x64.zip"
)
RERANK_LOCAL_SERVER_SHA256 = "6491e2f8e19dd9f1f6acf2c5944e01a6ff76cb9330ce0b915489d0b8aba68d19"
RERANK_LOCAL_MODEL_URL = (
    "https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF/resolve/"
    "3093af03b1a635e67b084b1d8c03c5f5e020fd05/bge-reranker-v2-m3-FP16.gguf"
)
RERANK_LOCAL_MODEL_SHA256 = "5df93be121c09c43432102ad2b9569d369ccb85c209ca7583e8ccd28f0e41b88"

# Query rewrite (Step 7c): if the best chunk scores below EVIDENCE_MIN_SCORE (reranker
# scale 0-1), the LLM rewrites the question once and we search again.
# Chosen on the 30 dev cases after looking at their scores (scripts/eval_evidence.py):
# below 0.25 are 5 of the 6 cases without an answer in the KB and 2 of the 24 with one.
EVIDENCE_MIN_SCORE = 0.25
REWRITE_MAX_CHARS = 200  # a longer reply is not a search query


# DeepSeek API (Steps 3d and 10, src/providers/deepseek.py).
# Checked 2026-12-26 at api-docs.deepseek.com (pricing, rate_limit, json_mode, tool_calls)
# and with the real GET /models. OpenAI-compatible API.

# Model. The ID is an alias: DeepSeek can put a newer version behind it.
# On the check date it was DeepSeek-V4.1-Flash-1214. The other model is deepseek-v4-pro.
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"

# Prices in USD per 1M tokens at peak time (UTC 01-04 and 06-10, Mon-Fri).
# Off-peak is half of that, so our cost estimates are an upper bound.
DEEPSEEK_PRICE_INPUT_CACHE_HIT_PER_M = 0.006
DEEPSEEK_PRICE_INPUT_CACHE_MISS_PER_M = 0.30
DEEPSEEK_PRICE_OUTPUT_PER_M = 1.20

# What the model can do and its limits. Facts from the docs, not our settings.
DEEPSEEK_SUPPORTS_JSON = True  # response_format json_object; the prompt must say "json"
DEEPSEEK_SUPPORTS_TOOLS = True  # tool calls; not used: the code picks the tool (docs/graph.md)
DEEPSEEK_CONTEXT_TOKENS = 1_048_576  # input and output together
DEEPSEEK_MAX_OUTPUT_TOKENS = 393_216
# Rate limit: requests running at the same time, per account. Above it: HTTP 429.
# The docs give no limit per minute.
DEEPSEEK_MAX_CONCURRENT_REQUESTS = 2500

# Our own settings for one call.
DEEPSEEK_THINKING = "disabled"  # no reasoning tokens: cheaper and faster for short answers
DEEPSEEK_TEMPERATURE = 0.0  # as little randomness as possible; replies can still differ a bit
DEEPSEEK_MAX_TOKENS = 800  # output limit for one answer
DEEPSEEK_TIMEOUT_SECONDS = 60.0
DEEPSEEK_MAX_RETRIES = 1  # one retry at most, never unbounded

# health() of every provider: one quick request without retries (Step 10).
HEALTH_TIMEOUT_SECONDS = 5.0
HEALTH_CHUNK_ID = "KB-VPN-002#000"  # any chunk that is always there

# Answer (Step 3d): pass only 3-6 chunks to the LLM (limit from CLAUDE.md).
ANSWER_MAX_CHUNKS = 5
# Current policies added next to older documents (src/retrieval/policies.py).
ANSWER_MAX_POLICIES = 2
ANSWER_MAX_WITH_POLICY = 6  # search results and policies together

# Chat UI (Step 4): a very long question costs more tokens, so cap its length.
CHAT_MAX_QUESTION_CHARS = 1000

# Online demo (Step 18, src/access.py, src/limits.py, docs/hosting.md).
APP_PASSWORD_MIN_CHARS = 12
WRONG_PASSWORD_PAUSE_SECONDS = 1.0
SOURCE_EXCERPT_CHARS = 300
# For all visitors together; a new day starts at 00:00 UTC. A question costs about $0.001.
QUESTIONS_PER_MINUTE = 6  # one visitor
QUESTIONS_PER_MINUTE_ALL = 20
QUESTIONS_PER_DAY = 200
USD_PER_DAY = 0.25
LIMIT_WARNING_SHARE = 0.8  # warn when this part of a daily limit is used

# LangGraph (Step 8, docs/graph.md). Limits per user turn, from CLAUDE.md.
MAX_REWRITES = 1
MAX_FALLBACKS = 1
MAX_READ_CALLS = 2  # searches, status lookups and ticket lookups together
MAX_WRITES = 1
# Total budget of one turn. Checked before every LLM call and search, so a call that
# has already started can still run until its own timeout.
TURN_BUDGET_SECONDS = 90.0
TURN_BUDGET_USD = 0.01  # a normal turn costs about $0.001
GRAPH_RECURSION_LIMIT = 20  # nodes per run; the longest path has 14
# Memory of the chat. The LLM sees the last messages as they are; when SUMMARY_AFTER_MESSAGES
# have come together, all but the last HISTORY_MESSAGES are replaced by a short summary.
# So one more small call in about every third question of a long chat.
HISTORY_MESSAGES = 6
SUMMARY_AFTER_MESSAGES = 12
SUMMARY_MAX_CHARS = 1000
PREVIOUS_ANSWER_CHARS = 2500  # the last answer, shown to the model so it does not repeat it
HISTORY_MESSAGE_CHARS = 500  # a longer one loses its middle

# Model router (Step 14, src/router.py, docs/router.md). The first usable model in the list
# gets the job, the next one is the reserve. Qwen takes part only if QWEN_BASE_URL is set.
# Checked on the 30 dev cases on 2026-12-29 (docs/evaluation.md):
# - routine answers: Qwen, as good as DeepSeek, and the rented GPU is paid by the hour anyway;
# - small jobs: DeepSeek, because Qwen misunderstood the user in 2 of 26 cases;
# - complex answers: DeepSeek, a guess: only one dev case is complex.
ROUTES = {
    "helper": ("deepseek", "qwen"),
    "routine": ("qwen", "deepseek"),
    "complex": ("deepseek", "qwen"),
}
ROUTER_LONG_QUESTION_CHARS = 300  # a longer question counts as complex; a guess
BREAKER_FAILURES = 2  # errors in a row before a model is paused
BREAKER_PAUSE_SECONDS = 60.0
CACHE_SECONDS = 3600.0  # so an edited document reaches everybody within an hour
CACHE_MAX_ANSWERS = 200
CACHE_MAX_SEARCHES = 200  # src/search_cache.py

# LangSmith traces (Step 17, src/tracing.py, docs/langsmith.md). Off unless LANGSMITH_TRACING=true.
# Checked 2026-12-27 (langchain.com/pricing): the free plan has 5,000 traces a month.
LANGSMITH_ENDPOINT = "https://api.smith.langchain.com"
LANGSMITH_SAMPLE_RATE = 1.0  # part of the questions that is recorded; 1.0 = all of them
LANGSMITH_TIMEOUT_MS = (3_000, 10_000)  # connect, read; sending never makes the user wait
# Step 19b: two datasets, so that an experiment on the dev cases cannot touch the held-out ones.
LANGSMITH_DATASETS = {"dev": "smartdesk-ai-dev", "heldout": "smartdesk-ai-heldout"}

# Exam (Step 20, src/exam.py, docs/evaluation.md). Fixed before the first run.
EXAM_FACTS_SHARE = 2 / 3  # a correct answer says at least this part of the expected facts
EXAM_WORKERS = 4  # cases at the same time
# Benchmark of Qwen (Step 15, src/bench.py, docs/benchmark.md). Fixed before the first run.
# name: (variant, layers whose experts stay in the normal memory). The most important ones first.
BENCH_SETUPS = {
    "q4": ("UD-Q4_K_M", 0),
    "q5": ("UD-Q5_K_M", 0),
    "q4-cpu10": ("UD-Q4_K_M", 10),  # one change: about 5 GB less GPU memory, for a 24 GB card
}
BENCH_ROUNDS = 3  # every prompt three times
BENCH_TIMEOUT_SECONDS = 180.0  # longer than in the bot: a slow answer is a result, not an error

# Costs (Step 21, scripts/cost_report.py, docs/costs.md). Measured on the 34 messages of the 30
# dev cases on 2026-12-29, DeepSeek at the peak price.
COST_PER_QUESTION_USD = 0.00049  # DeepSeek does everything
COST_PER_QUESTION_WITH_QWEN_USD = 0.00013  # what DeepSeek still costs if Qwen writes the answers
QWEN_SECONDS_PER_QUESTION = 2.3  # 77 s for the 34 messages, the server is never idle
EXAM_RIGHT_SHARE = 18 / 19
FORECAST_OUTSIDE_OFFICE = 0.2  # questions asked when the office GPU is off; a guess

# Local SQLite files (Steps 8-9), created on first use, never in Git.
CHECKPOINT_DB = ROOT / "data" / "checkpoints.db"
TICKETS_DB = ROOT / "data" / "tickets.db"
SQLITE_TIMEOUT_SECONDS = 5.0
TICKET_DETAILS_MAX_CHARS = 300  # the user's reply to the question under a ticket draft
SERVICE_STATUS_FILE = ROOT / "data" / "service_status.json"

# Qwen on Vast.ai (Step 5b: GPU choice). Sizes from the Hugging Face API, 2026-12-25.
QWEN_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN_GGUF_SIZE_GB = {"UD-Q4_K_M": 35.18, "UD-Q5_K_M": 42.38, "UD-Q6_K": 50.95}
# The second file of each variant is the n-gram table ("engram"). It can stay on the disk, so the
# GPU needs only the first file (docs/qwen_model_card.md).
QWEN_GGUF_GPU_GB = {"UD-Q4_K_M": 23.66, "UD-Q5_K_M": 27.02, "UD-Q6_K": 29.19}
QWEN_GGUF_REVISION = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"  # repository commit, 2026-12-09

# Qwen calls (src/providers/qwen.py). First values, not measured: tune on dev cases in Step 13.
QWEN_MODEL = "qwen4-35b-a3b"  # the name we give the server with --alias
QWEN_THINKING = False
QWEN_TEMPERATURE = 0.0  # the model card says 0.7 without thinking; we want steady answers
QWEN_MAX_TOKENS = 800
# Short and without retries: DeepSeek must still have time to answer (TURN_BUDGET_SECONDS).
QWEN_TIMEOUT_SECONDS = 30.0
QWEN_CONNECT_TIMEOUT_SECONDS = 5.0  # a switched-off server is noticed quickly
QWEN_MAX_RETRIES = 0
QWEN_GPU_USD_PER_HOUR = (
    0.281  # Quadro RTX 8000 48 GB, rented 2026-12-29; change it for another card
)
VAST_SEARCH_URL = "https://console.vast.ai/api/v0/bundles/"  # public offer search, no key
VAST_API_URL = "https://console.vast.ai/api"  # renting and deleting, needs VAST_API_KEY
VAST_TIMEOUT_SECONDS = 30.0
VAST_DISK_GB = 100  # Q4 + Q5 files for the Step 15 benchmark + system
VAST_MIN_RELIABILITY = 0.98
VAST_MAX_HOURS = 4.0  # the server deletes itself after this time, in case we forget it
VAST_START_TIMEOUT_SECONDS = 900  # wait for a rented machine to load the image

# Deployment (Step 12c, deploy/, docs/deployment.md). Checked 2026-12-26.
# Ready llama.cpp server image, release v1.2.0 (2026-12-16), pinned by digest.
QWEN_SERVER_IMAGE = (
    "ghcr.io/ggml-org/llama.cpp:server-cuda-v1.2.0"
    "@sha256:e9f4537d3414ae273e082ca8c75fef8f317d741d4e81a86dc43316c1b2110e33"
)
QWEN_MIN_CUDA = 12.8  # the image is built for CUDA 12.8; an older driver cannot run it
QWEN_CONTEXT_TOKENS = 16_384
QWEN_FREE_VRAM_GB = 3  # room for the context and buffers, estimate
QWEN_LOCAL_PORT = 8080
# SHA-256 of the two files of each variant, from the Hugging Face API.
QWEN_GGUF_SHA256 = {
    "UD-Q4_K_M": (
        "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    ),
    "UD-Q5_K_M": (
        "c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d",
        "936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e",
    ),
}


ENV_FILE = ROOT / ".env"  # exists only on a developer's computer


class Secrets(BaseSettings):
    """API keys, read from the environment or the local .env file."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    pinecone_api_key: SecretStr = SecretStr("")
    deepseek_api_key: SecretStr = SecretStr("")
    qwen_base_url: str = ""  # our llama-server, for example https://.../v1
    qwen_api_key: SecretStr = SecretStr("")
    vast_api_key: SecretStr = SecretStr("")
    langsmith_api_key: SecretStr = SecretStr("")
    app_password: SecretStr = SecretStr("")  # visitors of the online demo type it
    langsmith_tracing: bool = False
    langsmith_project: str = "smartdesk-ai"
    # Not a secret, but also read from .env: use only this model (experiments, Step 20).
    provider_override: Literal["", "deepseek", "qwen"] = ""
    # Not a secret: rerank on this computer instead of Pinecone. Empty = Pinecone.
    rerank_local_url: str = ""


def validate_namespace(namespace: str) -> str:
    """Only dev and test are allowed; the empty default namespace is not."""
    if namespace not in PINECONE_NAMESPACES:
        allowed = ", ".join(PINECONE_NAMESPACES)
        raise ValueError(f"namespace '{namespace}' is not allowed; use one of: {allowed}")
    return namespace


def get_secrets() -> Secrets:
    return Secrets()
