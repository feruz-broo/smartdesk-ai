"""Step 15: measure one Qwen server with 20 fixed prompts (docs/benchmark.md).

The prompts are built by the same functions as in the bot. Quality has two parts: what code can
check is checked here; the answers are judged later, when the rented server is already deleted.
"""

import statistics
import time
from functools import lru_cache
from typing import Literal

import yaml
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

from src import config
from src.answer import NOT_FOUND, build_messages, check_citations
from src.eval_cases import EvalCase, load_cases
from src.exam import percentile
from src.graph.prompts import (
    CLASSIFY_PROMPT,
    TICKET_PROMPT,
    Classification,
    first_json,
    format_chat,
)
from src.providers.qwen import QwenProvider
from src.retrieval.policies import with_current_policy
from src.retrieval.sparse import load_kb_records
from src.tools.search_knowledge_base import SearchHit
from src.tools.tickets import TicketDraft

PROMPTS_FILE = config.EVALS_DIR / "bench_prompts.yaml"


class BenchPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    job: Literal["answer", "intent", "ticket"]
    case: str
    chunks: list[str] = []
    expect: str


def load_prompts() -> list[BenchPrompt]:
    with open(PROMPTS_FILE, encoding="utf-8") as file:
        return [BenchPrompt(**item) for item in yaml.safe_load(file)]


def dev_cases() -> dict[str, EvalCase]:
    return {case.id: case for case in load_cases("dev")}


@lru_cache(maxsize=1)
def chunk_records() -> dict:
    return {record.id: record for record in load_kb_records()}


def hits(chunk_ids: list[str]) -> list[SearchHit]:
    records = chunk_records()
    fields = set(SearchHit.model_fields)
    found = [
        SearchHit(
            rank=rank,
            citation_id=chunk_id,
            score=0.0,
            text=records[chunk_id].text,
            **records[chunk_id].metadata.model_dump(include=fields - {"text"}),
        )
        for rank, chunk_id in enumerate(chunk_ids, start=1)
    ]
    return with_current_policy(found)  # as in the bot


def messages_for(prompt: BenchPrompt, case: EvalCase) -> list[dict]:
    if prompt.job == "answer":
        return build_messages(case.turns[-1], hits(prompt.chunks))
    system = CLASSIFY_PROMPT if prompt.job == "intent" else TICKET_PROMPT
    history = [{"role": "user", "content": turn} for turn in case.turns[:-1]]
    return [{"role": "system", "content": system}, *format_chat(history, case.turns[-1])]


# ---- one request ------------------------------------------------------------


def ask(client: OpenAI, messages: list[dict]) -> dict:
    """Send one prompt with the settings of the bot and measure it. Never raises on a bad reply."""
    settings = QwenProvider().defaults()
    extra = {**settings.pop("extra_body"), "cache_prompt": False}  # every request reads everything
    settings["timeout"] = config.BENCH_TIMEOUT_SECONDS
    started = time.perf_counter()
    first, text, finish, usage, timings = None, "", None, None, {}
    stream = client.chat.completions.create(
        model=config.QWEN_MODEL,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=extra,
        **settings,
    )
    for chunk in stream:
        if chunk.choices:
            piece = chunk.choices[0].delta.content or ""
            if piece and first is None:
                first = time.perf_counter() - started
            text += piece
            finish = chunk.choices[0].finish_reason or finish
        usage = chunk.usage or usage
        timings = (chunk.model_extra or {}).get("timings") or timings  # llama-server only
    return {
        "text": text.strip(),
        "seconds": round(time.perf_counter() - started, 3),
        "first_token_seconds": round(first, 3) if first is not None else None,
        "finish": finish,
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "output_tokens": usage.completion_tokens if usage else 0,
        "cached_tokens": timings.get("cache_n", 0),
        "prompt_ms": timings.get("prompt_ms"),
        "tokens_per_second": timings.get("predicted_per_second"),
    }


def check(prompt: BenchPrompt, text: str) -> dict:
    """What code can decide without a judge."""
    if prompt.job == "answer":
        if prompt.expect == "not_found":
            return {"right": NOT_FOUND in text}
        allowed = [hit.citation_id for hit in hits(prompt.chunks)]
        clean, valid, invalid = check_citations(text, allowed)
        return {"answer": clean, "citations": valid, "invalid_citations": invalid}
    schema, field = (
        (Classification, "intent") if prompt.job == "intent" else (TicketDraft, "category")
    )
    data = first_json(text)
    if prompt.job == "ticket":
        data.pop("question", None)  # as parse_draft does
    try:
        reply = schema.model_validate(data)
    except ValidationError:
        return {"json_ok": False, "right": False}
    return {"json_ok": True, "right": getattr(reply, field) == prompt.expect}


# ---- one configuration ------------------------------------------------------


def run_rounds(client: OpenAI, rounds: int, say=print) -> list[dict]:
    """First request = cold. Then one warm-up that is not counted, then all prompts `rounds` times."""
    cases = dev_cases()
    prompts = load_prompts()
    ready = [(prompt, messages_for(prompt, cases[prompt.case])) for prompt in prompts]
    records = [{"id": ready[0][0].id, "round": "cold", **ask(client, ready[0][1])}]
    ask(client, ready[1][1])
    for number in range(1, rounds + 1):
        for prompt, messages in ready:
            reply = ask(client, messages)
            record = {
                "id": prompt.id,
                "round": number,
                **reply,
                "check": check(prompt, reply["text"]),
            }
            records.append(record)
        say(f"  round {number} of {rounds} is done")
    return records


def summarize(records: list[dict]) -> dict:
    warm = [record for record in records if record["round"] != "cold"]
    cold = next(record for record in records if record["round"] == "cold")
    checks = [record["check"] for record in warm]
    asked_json = [found for found in checks if "json_ok" in found]
    coded = [found for found in checks if "right" in found]
    cited = [found for found in checks if "citations" in found]

    def values(name: str) -> list[float]:
        return [record[name] for record in warm if record[name] is not None]

    return {
        "requests": len(warm),
        "cold_first_request_s": cold["seconds"],
        "cold_first_token_s": cold["first_token_seconds"],
        "first_token_p50_s": percentile(values("first_token_seconds"), 0.5),
        "first_token_p95_s": percentile(values("first_token_seconds"), 0.95),
        "seconds_p50": percentile(values("seconds"), 0.5),
        "seconds_p95": percentile(values("seconds"), 0.95),
        "tokens_per_second": round(statistics.median(values("tokens_per_second") or [0]), 1),
        "prompt_ms_p50": percentile(values("prompt_ms"), 0.5),
        "over_app_timeout": sum(s > config.QWEN_TIMEOUT_SECONDS for s in values("seconds")),
        "cut_off": sum(record["finish"] == "length" for record in warm),
        "json_ok": share(asked_json, "json_ok"),
        "coded_right": share(coded, "right"),
        "with_valid_citation": round(sum(bool(c["citations"]) for c in cited) / len(cited), 4),
        "invented_citations": sum(len(c["invalid_citations"]) for c in cited),
    }


def share(found: list[dict], name: str) -> float:
    return round(sum(item[name] for item in found) / len(found), 4)
