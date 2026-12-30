"""Traces for LangSmith: what the bot did in every question (Step 17, docs/langsmith.md).

One question = one trace. Inside it: every graph node, the search and every model call.

Only a cleaned copy leaves this computer:
- clean() runs on everything before it is sent (inputs, outputs, metadata, errors);
- a message in which a secret was found is not traced at all;
- without LANGSMITH_TRACING=true nothing is sent, also if the environment says otherwise.
LangSmith is only an observer: if it is down, the chat works as usual.
"""

import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from langsmith import Client, trace, tracing_context
from langsmith.run_trees import RunTree
from pydantic import SecretStr

from src import config
from src.privacy import HIDDEN, hide_secrets
from src.retrieval.rerank import rerank_name

EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(?<![\w-])\+?\(?\d{1,4}\)?(?:[ .-]\(?\d{2,4}\)?){2,4}(?![\w-])")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4}")

# Who asked is not needed to find a mistake.
HIDDEN_FIELDS = ("user_id", "idempotency_key")


# ---- cleaning ---------------------------------------------------------------


@lru_cache(maxsize=1)
def our_keys() -> tuple[str, ...]:
    """The values of our own keys, in case one ever gets into a text."""
    values = [value for _, value in config.get_secrets() if isinstance(value, SecretStr)]
    return tuple(value.get_secret_value() for value in values if value.get_secret_value())


def clean_text(text: str) -> str:
    for key in our_keys():
        text = text.replace(key, HIDDEN)
    text = hide_secrets(text)[0]
    text = EMAIL_RE.sub("[email]", text)
    text = IP_RE.sub("[ip]", text)
    return PHONE_RE.sub(lambda m: m[0] if DATE_RE.fullmatch(m[0]) else "[phone]", text)


def clean(value):
    """The copy that LangSmith gets. Shorter too: a chunk is only its ID and score."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list):
        return [clean(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "citation_id" in value:
        return {name: value.get(name) for name in ("rank", "citation_id", "score")}
    if "started_at" in value:  # the whole graph state: leave out the empty fields and the chat
        value = {k: v for k, v in value.items() if v not in (None, "", [], {}) and k != "messages"}
    return {k: HIDDEN if k in HIDDEN_FIELDS and v else clean(v) for k, v in value.items()}


# ---- sending ----------------------------------------------------------------


class Tracing:
    """client=None: switched off."""

    def __init__(self, client: Client | None = None, project: str = "", tag: str = "app"):
        self.client = client
        self.project = project
        self.tag = tag  # who asked: the app or a check script

    @contextmanager
    def turn(
        self, name: str, thread_id: str, inputs: dict, skip: bool = False
    ) -> Iterator[RunTree | None]:
        """Everything inside belongs to one trace. Describe the result with finish_turn()."""
        if self.client is None or skip:
            with tracing_context(enabled=False):
                yield None
            return
        with (
            tracing_context(
                enabled=True,
                client=self.client,
                project_name=self.project,
                tags=[self.tag],
                metadata={"thread_id": thread_id},  # LangSmith shows one chat as one thread
            ),
            trace(name, inputs=inputs, metadata=settings()) as run,
        ):
            yield run

    def flush(self) -> None:
        """Wait until everything is sent. For scripts, which end right after the work."""
        if self.client:
            self.client.flush(timeout=20)


class NestedTracing(Tracing):
    """For the exam: the question becomes a part of the experiment's own trace."""

    @contextmanager
    def turn(
        self, name: str, thread_id: str, inputs: dict, skip: bool = False
    ) -> Iterator[RunTree | None]:
        with trace(name, inputs=inputs, metadata=settings()) as run:
            yield run


def open_tracing(tag: str = "app") -> Tracing:
    secrets = config.get_secrets()
    key = secrets.langsmith_api_key.get_secret_value()
    if not (secrets.langsmith_tracing and key):
        return Tracing()
    return Tracing(open_client(key), secrets.langsmith_project, tag)


def open_client(key: str, **options) -> Client:
    return Client(
        api_url=config.LANGSMITH_ENDPOINT,
        api_key=key,
        timeout_ms=config.LANGSMITH_TIMEOUT_MS,
        tracing_sampling_rate=config.LANGSMITH_SAMPLE_RATE,
        anonymizer=clean,
        omit_traced_runtime_info=True,  # nothing about the computer
        **options,
    )


# ---- what is written down ---------------------------------------------------


def finish_turn(run: RunTree | None, state: dict) -> None:
    """The summary of one question on the top line of the trace."""
    if run is None:
        return
    search = state["search_result"] or {}
    run.add_metadata(
        {
            "intent": state["intent"],
            "provider": state["provider"],
            "route_reason": state["route_reason"],
            "fallback": state["attempts"]["fallbacks"] > 0,
            "search_mode": search.get("mode"),
            "retrieval_ids": [chunk["citation_id"] for chunk in state["retrieved_chunks"]],
            "weak_evidence": state["weak_evidence"],
            "approval_state": state["approval_state"],
            "cost_usd_max": state["cost_estimate"],
        }
    )
    run.end(
        outputs={"answer": state["answer"], "citation_ids": state["citation_ids"]},
        error=state["error"],
    )


@contextmanager
def search_step(query: str) -> Iterator[RunTree]:
    rerank = {"rerank_model": rerank_name(), "rerank_candidates": config.RERANK_CANDIDATES}
    with trace("search", run_type="retriever", inputs={"query": query}, metadata=rerank) as run:
        yield run


def finish_search(run: RunTree, result, from_cache: bool = False) -> None:
    """IDs and scores, not the texts: those are in data/kb."""
    run.end(
        outputs={
            "mode": result.mode,
            "from_cache": from_cache,
            "rerank_error": result.rerank_error,
            "hits": [hit.model_dump() for hit in result.hits],
        }
    )


@contextmanager
def llm_step(job: str, provider: str, messages: list[dict], **why) -> Iterator[RunTree]:
    metadata = {"ls_provider": provider, "job": job, **why}
    inputs = {"messages": messages}
    with trace(f"{job}: {provider}", run_type="llm", inputs=inputs, metadata=metadata) as run:
        yield run


def finish_llm(run: RunTree, reply, error_kind: str) -> None:
    if reply is None:
        run.end(error=error_kind)
        return
    usage = reply.usage
    run.add_metadata({"ls_model_name": reply.model})
    run.set(
        usage_metadata={
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            "total_cost": usage.cost_usd,  # our own upper bound, not LangSmith's price list
        }
    )
    run.end(outputs={"messages": [{"role": "assistant", "content": reply.text}]})


@lru_cache(maxsize=1)
def settings() -> dict:
    """Which version answered. Needed to compare two versions later (Step 20)."""
    return {
        "commit": commit(),
        "deepseek_model": config.DEEPSEEK_MODEL,
        "qwen_model": f"{config.QWEN_GGUF_REPO}@{config.QWEN_GGUF_REVISION[:7]}",
        "index": config.PINECONE_INDEX_NAME,
        "namespace": config.PINECONE_NAMESPACE,
        "embed_model": config.EMBED_MODEL,
        "chunk_size": config.CHUNK_SIZE_TOKENS,
        "hybrid_weights": f"{config.HYBRID_DENSE_WEIGHT}/{config.HYBRID_SPARSE_WEIGHT}",
        "rerank_model": rerank_name(),
        "rerank_candidates": config.RERANK_CANDIDATES,
        "chunks_to_llm": config.ANSWER_MAX_CHUNKS,
    }


def commit() -> str:
    """The Git commit; "-dirty" means that some changes are not committed."""
    command = ["git", "describe", "--always", "--dirty", "--exclude", "*"]
    try:
        done = subprocess.run(
            command, cwd=config.ROOT, capture_output=True, text=True, timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip()
