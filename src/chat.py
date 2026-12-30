"""Chat logic for the Streamlit app: runs the graph for one user and one chat.

No Streamlit here, so it is easy to test. app.py only draws what this returns.
"""

import re
import uuid
from collections.abc import Callable

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel

from src import config
from src.graph.build import build_graph, open_checkpointer
from src.graph.state import new_turn
from src.limits import UsageLimits
from src.privacy import hide_secrets
from src.tracing import Tracing, finish_turn, open_tracing

WAITING_TEXT = "Here is the ticket draft. Nothing is saved until you approve it."
DECIDE_FIRST_TEXT = "Please approve or reject the ticket draft first."
NOTHING_TO_DECIDE_TEXT = "This draft is not waiting for a decision any more."


class Source(BaseModel):
    """A card under the answer."""

    citation_id: str
    title: str
    section: str
    excerpt: str


class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    citations: list[str] = []
    sources: list[Source] = []
    cost_usd: float = 0.0
    error: bool = False
    ticket_draft: dict | None = None  # set: the chat waits for Approve or Reject
    ticket_question: str | None = None  # a detail missing from the draft
    idempotency_key: str | None = None  # which draft the buttons belong to
    details: str = ""  # diagnostics: intent, model, attempts


class LiveText:
    """Shows an answer while it is written.

    Streamlit stops a script with an exception inside show() when the user clicks something or
    closes the page. The turn must still be finished, saved and counted, so the exception waits.
    """

    def __init__(self, write: Callable[[str], object]):
        self.write = write
        self.interrupted: BaseException | None = None

    def show(self, text: str) -> None:
        if self.interrupted is None:
            try:
                self.write(text)
            except BaseException as stop:  # noqa: BLE001 (raised again in finish)
                self.interrupted = stop

    def finish(self) -> None:
        if self.interrupted is not None:
            raise self.interrupted


def new_id() -> str:
    """A random ID that nobody can guess, for a user or a chat."""
    return uuid.uuid4().hex


class ChatService:
    def __init__(
        self,
        graph: CompiledStateGraph,
        tracing: Tracing | None = None,
        limits: UsageLimits | None = None,
    ):
        self.graph = graph
        self.limits = limits  # None: check scripts and tests
        self.tracing = tracing or Tracing()  # off

    def _state(self, thread_id: str, user_id: str):
        """The saved chat. A chat belongs to the user who started it."""
        snapshot = self.graph.get_state(run_config(thread_id))
        if snapshot.values and snapshot.values["user_id"] != user_id:
            raise PermissionError("this chat belongs to another user")
        return snapshot

    def ask(
        self,
        thread_id: str,
        user_id: str,
        message: str,
        on_text: Callable[[str], None] | None = None,
    ) -> ChatMessage:
        """Answer one message, or return a ticket draft that waits for approval.

        on_text: called with the checked text of the answer so far, while it is written.
        "" = start again, because the first model failed. The result is always the final word.
        """
        if self._state(thread_id, user_id).interrupts:
            return ChatMessage(role="assistant", content=DECIDE_FIRST_TEXT, error=True)
        if self.limits and (problem := self.limits.take(user_id)):
            return ChatMessage(role="assistant", content=problem, error=True)
        turn = new_turn(thread_id, user_id, message)
        # "I did not send it anywhere" must stay true, so a message with a secret has no trace.
        with self.tracing.turn(
            "question", thread_id, {"question": turn["question"]}, skip=turn["sensitive"]
        ) as trace:
            reply = self._run(thread_id, turn, trace, on_text)
        if self.limits:
            self.limits.add_cost(reply.cost_usd)
        return reply

    def decide(
        self, thread_id: str, user_id: str, key: str, approve: bool, details: str = ""
    ) -> ChatMessage:
        """Continue the stopped graph with the user's decision about draft `key`.

        `details`: the user's reply to the question under the draft, if any.
        """
        snapshot = self._state(thread_id, user_id)
        if not snapshot.interrupts or snapshot.values["idempotency_key"] != key:
            return ChatMessage(role="assistant", content=NOTHING_TO_DECIDE_TEXT, error=True)
        decision = {"decision": "approve" if approve else "reject", "idempotency_key": key}
        if approve and details.strip():
            decision["details"] = hide_secrets(details.strip())[0]
        already_paid = snapshot.values["cost_estimate"]  # shown with the draft
        with self.tracing.turn("ticket decision", thread_id, decision) as trace:
            reply = self._run(thread_id, Command(resume=decision), trace)
        return reply.model_copy(update={"cost_usd": reply.cost_usd - already_paid})

    def _run(self, thread_id: str, graph_input, trace=None, on_text=None) -> ChatMessage:
        # "custom" = only what the node `generate` shows, never its unchecked raw text.
        for text in self.graph.stream(graph_input, run_config(thread_id), stream_mode="custom"):
            if on_text:
                on_text(text)
        snapshot = self.graph.get_state(run_config(thread_id))
        state = snapshot.values
        waiting = bool(snapshot.interrupts)
        finish_turn(trace, state)
        return ChatMessage(
            role="assistant",
            content=WAITING_TEXT if waiting else state["answer"],
            citations=state["citation_ids"],
            sources=source_cards(state),
            cost_usd=state["cost_estimate"],
            error=bool(state["error"]),
            ticket_draft=state["ticket_draft"] if waiting else None,
            ticket_question=state.get("ticket_question") if waiting else None,
            idempotency_key=state["idempotency_key"] if waiting else None,
            details=describe(state),
        )


def run_config(thread_id: str) -> dict:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": config.GRAPH_RECURSION_LIMIT,
    }


def source_cards(state: dict) -> list[Source]:
    """One card for every cited chunk, in the order of the citations."""
    chunks = {chunk["citation_id"]: chunk for chunk in state["retrieved_chunks"]}
    cards = []
    for cid in state["citation_ids"]:
        if chunk := chunks.get(cid):
            section, excerpt = best_part(chunk["text"], state["query"] or state["question"])
            title = chunk["title"]
            cards.append(Source(citation_id=cid, title=title, section=section, excerpt=excerpt))
    return cards


def best_part(text: str, question: str) -> tuple[str, str]:
    """Heading and beginning of the part of a chunk that shares most words with the question."""
    words = set(re.findall(r"\w{3,}", question.lower()))
    parts = re.split(r"^#+ ", text, flags=re.MULTILINE)
    parts = [part for part in parts if part.partition("\n")[2].strip()]
    if not parts:
        return "", text.strip()[: config.SOURCE_EXCERPT_CHARS]
    best = max(parts, key=lambda part: len(words & set(re.findall(r"\w{3,}", part.lower()))))
    heading, _, body = best.partition("\n")
    body = re.sub(r"[*`]", "", body).strip()
    if len(body) > config.SOURCE_EXCERPT_CHARS:
        body = body[: config.SOURCE_EXCERPT_CHARS].rsplit(maxsplit=1)[0] + " ..."
    return heading.strip(), body


def describe(state: dict) -> str:
    """Diagnostics for the UI: what was decided, and one line per model call."""
    used, tokens = state["attempts"], state["token_usage"]
    parts = [f"intent: {state['intent'] or '-'}"]
    if state["route_reason"]:
        parts.append(f"model: {state['provider'] or '-'} ({state['route_reason']})")
    if state["rewritten_query"]:
        parts.append(f"second search: {state['rewritten_query']}")
    parts.append(f"read calls: {used['read_calls']}/{config.MAX_READ_CALLS}")
    parts.append(f"tokens: {tokens['prompt_tokens']} in, {tokens['completion_tokens']} out")
    lines = [" · ".join(parts)]
    for call in state.get("llm_calls", []):  # a chat saved before Step 14 has no log
        result = f"{call['status']}, {call['seconds']:.1f} s, <= ${call['cost_usd']:.5f}"
        lines.append(f"{call['job']} → {call['provider']}: {result} ({call['reason']})")
    return "\n".join(lines)


def open_service() -> ChatService:
    graph = build_graph(checkpointer=open_checkpointer())
    return ChatService(graph, open_tracing(), UsageLimits())


def total_cost(messages: list[ChatMessage]) -> float:
    return sum(message.cost_usd for message in messages)


def count_questions(messages: list[ChatMessage]) -> int:
    return sum(1 for message in messages if message.role == "user")
