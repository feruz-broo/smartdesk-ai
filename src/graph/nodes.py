"""The graph's nodes and the choices between them (Step 8, docs/graph.md).

A node takes the state and returns only the fields it changes. A function
named after_* reads the state and names the next node.

Rules enforced here in code, not by the LLM:
- limits per turn (spend, check_budget);
- only retrieved chunk IDs may be cited (validate);
- a ticket is written only in create_ticket, and only if approval_state is
  "approved", which only the user's click can set.
"""

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from typing import Literal

from langgraph.types import interrupt
from pinecone.errors import PineconeError

from src import config
from src.answer import NOT_FOUND, NOT_FOUND_TEXT, UNGROUNDED_TEXT, build_messages, check_citations
from src.graph.prompts import (
    CLASSIFY_PROMPT,
    DEFAULT_CLARIFICATION,
    TICKET_PROMPT,
    format_chat,
    parse_classification,
    parse_draft,
    parse_question,
    standalone_query,
)
from src.graph.state import State
from src.providers import open_providers
from src.providers.base import ChatResult, Provider, ProviderError, Usage
from src.retrieval.policies import with_current_policy
from src.retrieval.rewrite import is_better, is_weak, rewrite_query
from src.tools.search_knowledge_base import (
    SearchHit,
    SearchResult,
    search_knowledge_base_reranked,
)
from src.tools.service_status import lookup_service_status, service_ids
from src.tools.tickets import TICKET_ID_RE, Ticket, add_details, create_ticket, get_ticket

Llm = Callable[[list[dict]], ChatResult]

OUT_OF_SCOPE_TEXT = (
    "I can only help with IT questions: VPN, Wi-Fi, email, printers, passwords and software. "
    "I cannot reveal passwords, change accounts or security settings, or ignore my rules."
)
REJECTED_TEXT = "OK, I did not create a ticket."


class TurnError(RuntimeError):
    """The turn must stop: bad input or a limit is reached. The text is shown to the user."""


@dataclass(frozen=True)
class Deps:
    """Everything outside the graph. Tests replace these with fakes."""

    search: Callable[[str], SearchResult] = search_knowledge_base_reranked
    providers: dict[str, Provider] = field(default_factory=open_providers)
    lookup_status: Callable = lookup_service_status
    create_ticket: Callable = create_ticket
    get_ticket: Callable = get_ticket

    @property
    def helper_llm(self) -> Llm:
        """The model for small jobs: classify, rewrite, ticket draft."""
        return self.providers[config.PROVIDER_ORDER[0]].invoke


# ---- limits and errors ----------------------------------------------------


def spend(state: State, what: str, limit: int) -> dict:
    """Count one more attempt; stop the turn if the limit is already used up."""
    attempts = state["attempts"]
    if attempts[what] >= limit:
        raise TurnError(f"The limit for one question is reached ({what}: {limit}).")
    return {**attempts, what: attempts[what] + 1}


def check_budget(state: State) -> None:
    """Stop before a new external call if this turn took too long or cost too much."""
    if time.time() - state["started_at"] > config.TURN_BUDGET_SECONDS:
        raise TurnError("This took too long, so I stopped. Please try again.")
    if state["cost_estimate"] >= config.TURN_BUDGET_USD:
        raise TurnError("The budget for one question is used up. Please ask a shorter question.")


def add_usage(state: State, usage: Usage) -> dict:
    total = state["token_usage"]
    return {
        "token_usage": {
            "prompt_tokens": total["prompt_tokens"] + usage.prompt_tokens,
            "completion_tokens": total["completion_tokens"] + usage.completion_tokens,
        },
        "cost_estimate": state["cost_estimate"] + usage.cost_usd,
    }


def describe_error(error: Exception) -> str:
    if isinstance(error, RuntimeError) and not isinstance(
        error, PineconeError
    ):  # our own messages (also ProviderError): safe to show
        return str(error)
    # Only the type: a service's error text may repeat request data.
    return f"A service did not answer ({type(error).__name__}). Please try again later."


def guarded(node):
    """Expected failures go into state["error"], and the graph goes to "recover".

    Anything else is a bug and must stay visible.
    """

    @wraps(node)
    def run(self, state: State) -> dict:
        try:
            return node(self, state)
        except (RuntimeError, PineconeError, sqlite3.Error) as error:
            return {"error": describe_error(error)}

    return run


# ---- nodes ----------------------------------------------------------------


class Nodes:
    def __init__(self, deps: Deps):
        self.deps = deps

    @guarded
    def classify(self, state: State) -> dict:
        """Check the input, find the intent, make the question complete with the chat memory."""
        message = state["question"]
        if not message:
            raise TurnError("Please write a question.")
        if len(message) > config.CHAT_MAX_QUESTION_CHARS:
            raise TurnError(f"Please use at most {config.CHAT_MAX_QUESTION_CHARS} characters.")
        history = state["messages"][:-1]
        prompt = [{"role": "system", "content": CLASSIFY_PROMPT}, *format_chat(history, message)]
        reply = self.deps.helper_llm(prompt)
        found = parse_classification(reply.text)
        update = {
            "turn": state.get("turn", 0) + 1,
            "intent": found.intent,
            "query": standalone_query(message, found.query, history),
            "service": (found.service or "").strip()[:50] or None,
            **add_usage(state, reply.usage),
        }
        if found.intent == "clarification":
            update["answer"] = (found.clarifying_question or "").strip() or DEFAULT_CLARIFICATION
        elif found.intent == "out_of_scope":
            update["answer"] = OUT_OF_SCOPE_TEXT
        return update

    @guarded
    def retrieve(self, state: State) -> dict:
        """Hybrid search + rerank. The second time it uses the rewritten query."""
        check_budget(state)
        attempts = spend(state, "read_calls", config.MAX_READ_CALLS)
        result = self.deps.search(state["rewritten_query"] or state["query"])
        if state["search_result"]:
            first = SearchResult.model_validate(state["search_result"])
            result = result if is_better(result, first) else first
        return {"attempts": attempts, "search_result": to_plain(result)}

    def assess(self, state: State) -> dict:
        """Is the evidence good enough?"""
        result = SearchResult.model_validate(state["search_result"])
        hits = with_current_policy(result.hits[: config.ANSWER_MAX_CHUNKS])
        chunks = [hit.model_dump() for hit in hits]
        update = {"weak_evidence": is_weak(result), "retrieved_chunks": chunks}
        if not chunks:
            update["answer"] = NOT_FOUND_TEXT  # used if a rewrite does not help either
        return update

    @guarded
    def rewrite(self, state: State) -> dict:
        """Weak evidence: ask once for a better search query."""
        check_budget(state)
        attempts = spend(state, "rewrites", config.MAX_REWRITES)
        try:
            query, usage = rewrite_query(state["query"], self.deps.helper_llm)
        except ProviderError:
            return {"attempts": attempts}  # the rewrite only helps; go on without it
        return {"attempts": attempts, "rewritten_query": query, **add_usage(state, usage)}

    @guarded
    def router(self, state: State) -> dict:
        """Choose the model. Real rules (privacy, budget, length) come in Step 14."""
        failed = state["failed_providers"]
        name = next_provider(self.deps, failed)
        if name is None:
            raise TurnError("No language model is available. Please try again later.")
        if not failed:
            return {"provider": name, "route_reason": f"{name}: first available provider"}
        return {
            "provider": name,
            "route_reason": f"{name}: fallback, {failed[-1]} did not answer",
            "attempts": spend(state, "fallbacks", config.MAX_FALLBACKS),
            "error": None,
        }

    @guarded
    def generate(self, state: State) -> dict:
        """Ask the chosen model to answer from the chunks."""
        check_budget(state)
        hits = [SearchHit.model_validate(chunk) for chunk in state["retrieved_chunks"]]
        question = state["question"]
        if state["query"] != question:
            question += f"\n(In this conversation it means: {state['query']})"
        name = state["provider"]
        try:
            reply = self.deps.providers[name].invoke(build_messages(question, hits))
        except ProviderError as error:
            return {
                "failed_providers": [*state["failed_providers"], name],
                "error": describe_error(error),
            }
        return {"raw_answer": reply.text, **add_usage(state, reply.usage)}

    def validate(self, state: State) -> dict:
        """Keep only citations of retrieved chunks; no valid citation = no answer."""
        if state["raw_answer"].startswith(NOT_FOUND):
            return {"answer": NOT_FOUND_TEXT}
        allowed = [chunk["citation_id"] for chunk in state["retrieved_chunks"]]
        text, valid, _ = check_citations(state["raw_answer"], allowed)
        return {"answer": text if valid else UNGROUNDED_TEXT, "citation_ids": valid}

    @guarded
    def service_status(self, state: State) -> dict:
        """Answer from the status file, without the LLM."""
        attempts = spend(state, "read_calls", config.MAX_READ_CALLS)
        status = self.deps.lookup_status(state["service"]) if state["service"] else None
        if status is None:
            names = ", ".join(service_ids())
            return {"attempts": attempts, "answer": f"Which service do you mean: {names}?"}
        lines = [f"**{status.name}: {status.status}** (as of {status.as_of})", status.summary]
        if status.affected:
            lines.append(f"Affected: {', '.join(status.affected)}.")
        if status.expected_resolution:
            lines.append(f"Expected to end: {status.expected_resolution}.")
        return {"attempts": attempts, "answer": "\n\n".join(lines)}

    @guarded
    def ticket_lookup(self, state: State) -> dict:
        """Show the user's own ticket."""
        attempts = spend(state, "read_calls", config.MAX_READ_CALLS)
        ticket_id = TICKET_ID_RE.search(state["question"])[0]
        ticket = self.deps.get_ticket(ticket_id, user_id=state["user_id"])
        if ticket is None:
            return {"attempts": attempts, "answer": f"You have no ticket {ticket_id.upper()}."}
        return {
            "attempts": attempts,
            "answer": show_ticket(ticket),
            "ticket_id": ticket.ticket_id,
        }

    @guarded
    def ticket_draft(self, state: State) -> dict:
        """Prepare a draft. Nothing is saved here."""
        check_budget(state)
        messages = format_chat(state["messages"][:-1], state["question"])
        reply = self.deps.helper_llm([{"role": "system", "content": TICKET_PROMPT}, *messages])
        return {
            "ticket_draft": parse_draft(reply.text, state["question"]).model_dump(),
            "ticket_question": parse_question(reply.text),
            # One key per question, fixed BEFORE approval: a repeat cannot make a second ticket.
            "idempotency_key": f"{state['thread_id']}:{state['turn']}",
            "approval_state": "pending",
            **add_usage(state, reply.usage),
        }

    def approval(self, state: State) -> dict:
        """Stop and wait. Only an exact "approve" for this very draft counts as a yes.

        The user may add a missing detail in their own words; the LLM does not touch it.
        """
        key, draft = state["idempotency_key"], state["ticket_draft"]
        question = state.get("ticket_question")
        decision = interrupt(
            {"ticket_draft": draft, "ticket_question": question, "idempotency_key": key}
        )
        details = decision.get("details") if isinstance(decision, dict) else None
        yes = {"decision": "approve", "idempotency_key": key}
        if decision == yes:
            return {"approval_state": "approved"}
        if isinstance(details, str) and decision == {**yes, "details": details}:
            draft = add_details(draft, question, details)
            return {"approval_state": "approved", "ticket_draft": draft}
        return {"approval_state": "rejected", "answer": REJECTED_TEXT}

    @guarded
    def create_ticket(self, state: State) -> dict:
        """The only write. Checks the approval again, whatever path led here."""
        if state["approval_state"] != "approved":
            raise TurnError("A ticket needs your approval first.")
        attempts = spend(state, "writes", config.MAX_WRITES)
        ticket = self.deps.create_ticket(
            **state["ticket_draft"],
            idempotency_key=state["idempotency_key"],
            user_id=state["user_id"],
        )
        return {
            "attempts": attempts,
            "ticket_id": ticket.ticket_id,
            "answer": f"Your ticket is created.\n\n{show_ticket(ticket)}",
        }

    def recover(self, state: State) -> dict:
        """Something failed: say so instead of guessing."""
        return {"answer": f"Cannot answer: {state['error']}", "citation_ids": []}

    def finish(self, state: State) -> dict:
        """Remember the answer for the next questions."""
        return {"messages": [{"role": "assistant", "content": state["answer"]}]}


def show_ticket(ticket: Ticket) -> str:
    """The saved ticket, with the detail the user added before Approve."""
    description = ticket.description.replace("\n", "\n\n")  # Markdown joins single lines
    return (
        f"**{ticket.ticket_id}: {ticket.subject}**\n\n{description}\n\n"
        f"Category: {ticket.category}. Priority: {ticket.priority}. Created: {ticket.created_at}."
    )


def to_plain(result: SearchResult) -> dict:
    return result.model_dump(exclude={"citation_ids"})  # computed from hits, not a field


def next_provider(deps: Deps, failed: list[str]) -> str | None:
    """The first configured provider that has not failed in this turn."""
    names = (name for name in config.PROVIDER_ORDER if name in deps.providers)
    return next((name for name in names if name not in failed), None)


# ---- conditional edges ----------------------------------------------------


def after_classify(
    state: State,
) -> Literal["retrieve", "service_status", "ticket_lookup", "ticket_draft", "finish", "recover"]:
    if state["error"]:
        return "recover"
    if state["intent"] == "knowledge":
        return "retrieve"
    if state["intent"] == "status":
        return "service_status"
    if state["intent"] == "ticket":
        return "ticket_lookup" if TICKET_ID_RE.search(state["question"]) else "ticket_draft"
    return "finish"  # clarification, out_of_scope: the text is ready


def after_assess(state: State) -> Literal["rewrite", "router", "finish"]:
    if state["weak_evidence"] and state["attempts"]["rewrites"] < config.MAX_REWRITES:
        return "rewrite"
    return "router" if state["retrieved_chunks"] else "finish"


def after_rewrite(state: State) -> Literal["retrieve", "router", "finish", "recover"]:
    if state["error"]:
        return "recover"
    if state["rewritten_query"]:
        return "retrieve"
    return "router" if state["retrieved_chunks"] else "finish"


def after_generate(deps: Deps):
    def choose(state: State) -> Literal["validate", "router", "recover"]:
        if not state["error"]:
            return "validate"
        can_retry = (
            state["provider"] in state["failed_providers"]
            and state["attempts"]["fallbacks"] < config.MAX_FALLBACKS
            and next_provider(deps, state["failed_providers"]) is not None
        )
        return "router" if can_retry else "recover"

    return choose


def after_ticket_draft(state: State) -> Literal["approval", "recover"]:
    return "recover" if state["error"] else "approval"


def after_approval(state: State) -> Literal["create_ticket", "finish"]:
    return "create_ticket" if state["approval_state"] == "approved" else "finish"


def error_or(next_node: str):
    def choose(state: State) -> str:
        return "recover" if state["error"] else next_node

    return choose
