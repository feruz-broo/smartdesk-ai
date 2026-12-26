"""The graph's typed state: everything the nodes know about one chat.

Only plain values (str, int, dict, list), so SQLite checkpoints can store it.
`messages` and `turn` live as long as the chat. All other fields are about the
current question and are reset by new_turn().
"""

import operator
import time
from typing import Annotated, Literal, TypedDict

Intent = Literal["knowledge", "status", "ticket", "clarification", "out_of_scope"]
ApprovalState = Literal["none", "pending", "approved", "rejected"]


class Attempts(TypedDict):
    """What this turn has used up. The limits are in src/config.py."""

    rewrites: int
    fallbacks: int
    read_calls: int
    writes: int


class TokenUsage(TypedDict):
    prompt_tokens: int
    completion_tokens: int


class State(TypedDict, total=False):
    # the whole chat
    thread_id: str
    user_id: str
    messages: Annotated[list[dict], operator.add]  # nodes return only the new ones
    turn: int
    # the current question
    question: str  # exactly what the user wrote
    started_at: float
    intent: Intent | None
    query: str  # what we search for; makes sense without the earlier messages
    service: str | None  # for intent "status"
    rewritten_query: str | None
    search_result: dict | None  # best search so far (SearchResult as a dict)
    retrieved_chunks: list[dict]  # chunks given to the LLM
    weak_evidence: bool
    provider: str | None
    route_reason: str
    failed_providers: list[str]
    raw_answer: str  # the LLM's text before validation
    answer: str  # what the user sees
    citation_ids: list[str]
    ticket_draft: dict | None
    ticket_question: str | None  # a detail missing from the draft
    idempotency_key: str | None
    approval_state: ApprovalState
    ticket_id: str | None
    attempts: Attempts
    token_usage: TokenUsage
    cost_estimate: float  # USD, upper bound
    error: str | None  # set by a failed node; leads to "recover"


def new_turn(thread_id: str, user_id: str, message: str) -> State:
    """Graph input for a new user message: resets everything except the chat itself."""
    message = message.strip()
    return State(
        thread_id=thread_id,
        user_id=user_id,
        messages=[{"role": "user", "content": message}],  # added to the earlier ones
        question=message,
        started_at=time.time(),
        intent=None,
        query="",
        service=None,
        rewritten_query=None,
        search_result=None,
        retrieved_chunks=[],
        weak_evidence=False,
        provider=None,
        route_reason="",
        failed_providers=[],
        raw_answer="",
        answer="",
        citation_ids=[],
        ticket_draft=None,
        ticket_question=None,
        idempotency_key=None,
        approval_state="none",
        ticket_id=None,
        attempts=Attempts(rewrites=0, fallbacks=0, read_calls=0, writes=0),
        token_usage=TokenUsage(prompt_tokens=0, completion_tokens=0),
        cost_estimate=0.0,
        error=None,
    )
