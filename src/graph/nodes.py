"""The graph's nodes and the choices between them (Step 8, docs/graph.md).

A node takes the state and returns only the fields it changes. A function
named after_* reads the state and names the next node.

Rules enforced here in code, not by the LLM:
- limits per turn (spend, check_budget), at most one reserve model (ask_llm);
- a message with a password or key goes to no outside service (quick_reply);
- only retrieved chunk IDs may be cited (validate), also while the answer is being written;
- a ticket is written only in create_ticket, and only if approval_state is
  "approved", which only the user's click can set.
"""

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from typing import Literal

from langgraph.config import get_stream_writer
from langgraph.types import interrupt
from pinecone.errors import PineconeError

from src import config
from src.answer import (
    NOT_FOUND,
    NOT_FOUND_TEXT,
    UNGROUNDED_TEXT,
    build_messages,
    check_citations,
    safe_part,
)
from src.graph.prompts import (
    CLASSIFY_PROMPT,
    DEFAULT_CLARIFICATION,
    TICKET_PROMPT,
    check_summary,
    format_chat,
    parse_classification,
    parse_draft,
    parse_question,
    standalone_query,
    summary_messages,
)
from src.graph.state import State
from src.providers import open_providers
from src.providers.base import ChatResult, OnText, Provider, ProviderError
from src.retrieval.policies import with_current_policy
from src.retrieval.rewrite import check_rewrite, codes, is_better, is_weak, rewrite_messages
from src.router import AnswerCache, JobKind, Route, Router, answer_kind, greeting_reply
from src.search_cache import SearchCache
from src.tools.search_knowledge_base import (
    SearchHit,
    SearchResult,
    search_knowledge_base_reranked,
)
from src.tools.service_status import lookup_service_status, service_ids
from src.tools.tickets import TICKET_ID_RE, Ticket, add_details, create_ticket, get_ticket
from src.tracing import finish_llm, finish_search, llm_step, search_step

OUT_OF_SCOPE_TEXT = (
    "I can only help with IT questions: VPN, Wi-Fi, email, printers, passwords and software. "
    "I cannot reveal passwords, change accounts or security settings, or ignore my rules."
)
REJECTED_TEXT = "OK, I did not create a ticket."
SENSITIVE_TEXT = (
    "Your message seems to contain a password, key or card number, so I did not send it anywhere. "
    "Please write it again without the secret. If the password is real, change it to be safe."
)
NO_MODEL_TEXT = "No language model is available now. Please try again in a few minutes."


class TurnError(RuntimeError):
    """The turn must stop: bad input or a limit is reached. The text is shown to the user."""


@dataclass(frozen=True)
class Deps:
    """Everything outside the graph. Tests replace these with fakes."""

    search: Callable[[str], SearchResult] = search_knowledge_base_reranked
    providers: dict[str, Provider] = field(default_factory=open_providers)
    override: str = field(default_factory=lambda: config.get_secrets().provider_override)
    lookup_status: Callable = lookup_service_status
    create_ticket: Callable = create_ticket
    get_ticket: Callable = get_ticket


# ---- limits and errors ----------------------------------------------------


def spend(state: State, what: str, limit: int) -> dict:
    """Count one more attempt; stop the turn if the limit is already used up."""
    attempts = state["attempts"]
    if attempts[what] >= limit:
        raise TurnError(f"The limit for one question is reached ({what}: {limit}).")
    return {**attempts, what: attempts[what] + 1}


def budget_problem(state: State) -> str | None:
    """Has this turn taken too long or cost too much?"""
    if time.time() - state["started_at"] > config.TURN_BUDGET_SECONDS:
        return "This took too long, so I stopped. Please try again."
    if state["cost_estimate"] >= config.TURN_BUDGET_USD:
        return "The budget for one question is used up. Please ask a shorter question."
    return None


def check_budget(state: State) -> None:
    """Stop before a new external call."""
    if problem := budget_problem(state):
        raise TurnError(problem)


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
        self.models = Router(deps.providers, deps.override)
        self.cache = AnswerCache()
        self.searches = SearchCache()

    def ask_llm(
        self,
        state: State,
        job: str,
        messages: list[dict],
        kind: JobKind = "helper",
        route: Route | None = None,
        on_text: OnText | None = None,
    ) -> tuple[ChatResult | None, dict]:
        """One LLM job: the chosen model, and after an error the reserve model.

        Returns the reply and the fields to save. No reply = nobody answered, and
        the fields contain the error. Every call, also a failed one, is logged.
        on_text: gets the text while it is written; "" if the model failed in the middle.
        """
        calls, failed = list(state["llm_calls"]), list(state["failed_providers"])
        attempts, tokens = dict(state["attempts"]), dict(state["token_usage"])
        cost, error, reply = state["cost_estimate"], NO_MODEL_TEXT, None
        is_fallback = False
        route = route or self.models.choose(kind, f"small job ({job})", failed)
        while route and not reply:
            started = time.perf_counter()
            reason = {"route_reason": route.reason, "fallback": is_fallback}
            with llm_step(job, route.provider, messages, **reason) as trace:
                try:
                    reply = self.deps.providers[route.provider].invoke(messages, on_text=on_text)
                    status = "ok"
                    self.models.breaker.worked(route.provider)
                except ProviderError as problem:
                    status, error = problem.kind, str(problem)
                    self.models.breaker.failed(route.provider, problem.kind)
                finish_llm(trace, reply, status)
            used = {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
            if reply:
                used = {name: getattr(reply.usage, name) for name in used}
            tokens["prompt_tokens"] += used["prompt_tokens"]
            tokens["completion_tokens"] += used["completion_tokens"]
            cost += used["cost_usd"]
            calls.append(
                {
                    "job": job,
                    "provider": route.provider,
                    "reason": route.reason,
                    "fallback": is_fallback,
                    "status": status,
                    "seconds": round(time.perf_counter() - started, 2),
                    "prompt_tokens_estimate": sum(len(m["content"]) for m in messages) // 4,
                    **used,
                }
            )
            if not reply:
                if on_text:
                    on_text("")
                failed.append(route.provider)
                why = f"fallback: {route.provider} failed ({status})"
                route = None
                if attempts["fallbacks"] < config.MAX_FALLBACKS and not budget_problem(state):
                    route = self.models.choose_reserve(kind, why, failed)
                if route:
                    route = Route(route.provider, why)
                    is_fallback = True
                    attempts["fallbacks"] += 1
        return reply, {
            "llm_calls": calls,
            "failed_providers": failed,
            "attempts": attempts,
            "token_usage": tokens,
            "cost_estimate": cost,
            "error": None if reply else error,
        }

    @guarded
    def quick_reply(self, state: State) -> dict:
        """Check the message; answer without a model if that is safe."""
        message = state["question"]
        if not message:
            raise TurnError("Please write a question.")
        if len(message) > config.CHAT_MAX_QUESTION_CHARS:
            raise TurnError(f"Please use at most {config.CHAT_MAX_QUESTION_CHARS} characters.")
        update = {"turn": state.get("turn", 0) + 1}
        if state["sensitive"]:
            return {**update, "answer": SENSITIVE_TEXT, "route_reason": "no model: secret found"}
        if greeting := greeting_reply(message):
            return {**update, "answer": greeting, "route_reason": "no model: greeting"}
        # A later question may depend on the chat ("and then?"), and an experiment needs real calls.
        can_use_cache = len(state["messages"]) == 1 and not self.deps.override
        if can_use_cache and (saved := self.cache.get(message)):
            return {
                **update,
                "intent": "knowledge",
                "answer": saved.text,
                "citation_ids": saved.citation_ids,
                "route_reason": "no model: the same question was answered recently",
            }
        return update

    @guarded
    def summarize(self, state: State) -> dict:
        """A long chat: replace its older messages by a summary. The full text stays saved."""
        done = state.get("summarized", 0)
        old = state["messages"][done : -1 - config.HISTORY_MESSAGES]
        before = state.get("summary", "")
        reply, log = self.ask_llm(state, "summary", summary_messages(before, old))
        # The summary only helps, so an error does not stop the turn. The next question tries again.
        summary = check_summary(reply.text, before, old) if reply else None
        if summary is None:
            return {**log, "error": None}
        return {**log, "summary": summary, "summarized": done + len(old)}

    @guarded
    def classify(self, state: State) -> dict:
        """Find the intent, make the question complete with the chat memory."""
        message, history = state["question"], state["messages"][:-1]
        prompt = [{"role": "system", "content": CLASSIFY_PROMPT}, *chat_memory(state)]
        reply, log = self.ask_llm(state, "intent", prompt)
        if reply is None:
            return log
        found = parse_classification(reply.text)
        intent = found.intent
        if intent == "clarification" and codes(message):
            intent = "knowledge"  # an error code is enough to search
        update = {
            **log,
            "intent": intent,
            "query": standalone_query(message, found.query, history),
            "service": (found.service or "").strip()[:50] or None,
        }
        if intent == "clarification":
            update["answer"] = (found.clarifying_question or "").strip() or DEFAULT_CLARIFICATION
        elif intent == "out_of_scope":
            update["answer"] = OUT_OF_SCOPE_TEXT
        return update

    @guarded
    def retrieve(self, state: State) -> dict:
        """Hybrid search + rerank. The second time it uses the rewritten query."""
        check_budget(state)
        attempts = spend(state, "read_calls", config.MAX_READ_CALLS)
        query = state["rewritten_query"] or state["query"]
        with search_step(query) as trace:
            # An experiment needs real searches.
            saved = None if self.deps.override else self.searches.get(query)
            result = saved or self.deps.search(query)
            finish_search(trace, result, from_cache=saved is not None)
        if not saved:
            self.searches.put(query, result)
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
        state = {**state, "attempts": spend(state, "rewrites", config.MAX_REWRITES)}
        reply, log = self.ask_llm(state, "rewrite", rewrite_messages(state["query"]))
        # The rewrite only helps, so an error does not stop the turn.
        query = check_rewrite(state["query"], reply.text) if reply else None
        return {**log, "rewritten_query": query, "error": None}

    @guarded
    def router(self, state: State) -> dict:
        """Choose the model for the answer, BEFORE calling it (rules: src/router.py)."""
        check_budget(state)
        kind, why = answer_kind(state["question"], state["weak_evidence"])
        route = self.models.choose(kind, why, state["failed_providers"])
        if route is None:
            raise TurnError(NO_MODEL_TEXT)
        return {"provider": route.provider, "route_reason": route.reason}

    @guarded
    def generate(self, state: State) -> dict:
        """Ask the chosen model to answer from the chunks; AFTER an error, the reserve model.

        The answer is shown while it is written, but only its checked part (safe_part).
        """
        hits = [SearchHit.model_validate(chunk) for chunk in state["retrieved_chunks"]]
        question = state["question"]
        if state["query"] != question:
            question += f"\n(In this conversation it means: {state['query']})"
        kind, _ = answer_kind(state["question"], state["weak_evidence"])
        route = Route(state["provider"], state["route_reason"])
        earlier = [m["content"] for m in state["messages"] if m["role"] == "assistant"]
        prompt = build_messages(question, hits, earlier[-1] if earlier else "")
        allowed, show, shown = [hit.citation_id for hit in hits], get_stream_writer(), ""

        def on_text(raw: str) -> None:
            nonlocal shown
            text = safe_part(raw, allowed)
            if text != shown:
                show(text)
                shown = text

        reply, log = self.ask_llm(state, "answer", prompt, kind, route, on_text)
        last = log["llm_calls"][-1]
        return {
            **log,
            "provider": last["provider"],
            "route_reason": last["reason"],
            "raw_answer": reply.text if reply else "",
        }

    def validate(self, state: State) -> dict:
        """Keep only citations of retrieved chunks; no valid citation = no answer."""
        if state["raw_answer"].startswith(NOT_FOUND):
            return {"answer": NOT_FOUND_TEXT}
        allowed = [chunk["citation_id"] for chunk in state["retrieved_chunks"]]
        text, valid, _ = check_citations(state["raw_answer"], allowed)
        first_question = len(state["messages"]) == 1
        if valid and first_question and not state["weak_evidence"] and not self.deps.override:
            self.cache.put(state["question"], text, valid)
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
        prompt = [{"role": "system", "content": TICKET_PROMPT}, *chat_memory(state)]
        reply, log = self.ask_llm(state, "draft", prompt)
        if reply is None:
            return log
        return {
            **log,
            "ticket_draft": parse_draft(reply.text, state["question"]).model_dump(),
            "ticket_question": parse_question(reply.text),
            # One key per question, fixed BEFORE approval: a repeat cannot make a second ticket.
            "idempotency_key": f"{state['thread_id']}:{state['turn']}",
            "approval_state": "pending",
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
        """Something failed: say so instead of guessing, and show what was already found."""
        answer, found = f"Cannot answer: {state['error']}", []
        if state["retrieved_chunks"] and not state["weak_evidence"]:
            titles = dict.fromkeys(chunk["title"] for chunk in state["retrieved_chunks"])
            answer += "\n\nThese documents may help:\n" + "\n".join(f"- {t}" for t in titles)
            found = [chunk["citation_id"] for chunk in state["retrieved_chunks"]]
        return {"answer": answer, "citation_ids": found}

    def finish(self, state: State) -> dict:
        """Remember the answer for the next questions."""
        return {"messages": [{"role": "assistant", "content": state["answer"]}]}


def chat_memory(state: State) -> list[dict]:
    """The chat for the LLM: a summary of the older messages, the last ones and the new one."""
    recent = state["messages"][state.get("summarized", 0) : -1]
    return format_chat(recent, state["question"], state.get("summary", ""))


def show_ticket(ticket: Ticket) -> str:
    """The saved ticket, with the detail the user added before Approve."""
    description = ticket.description.replace("\n", "\n\n")  # Markdown joins single lines
    return (
        f"**{ticket.ticket_id}: {ticket.subject}**\n\n{description}\n\n"
        f"Category: {ticket.category}. Priority: {ticket.priority}. Created: {ticket.created_at}."
    )


def to_plain(result: SearchResult) -> dict:
    return result.model_dump(exclude={"citation_ids"})  # computed from hits, not a field


# ---- conditional edges ----------------------------------------------------


def after_quick_reply(state: State) -> Literal["summarize", "classify", "finish", "recover"]:
    if state["error"]:
        return "recover"
    if state["answer"]:
        return "finish"
    waiting = len(state["messages"]) - 1 - state.get("summarized", 0)
    return "summarize" if waiting >= config.SUMMARY_AFTER_MESSAGES else "classify"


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


def after_ticket_draft(state: State) -> Literal["approval", "recover"]:
    return "recover" if state["error"] else "approval"


def after_approval(state: State) -> Literal["create_ticket", "finish"]:
    return "create_ticket" if state["approval_state"] == "approved" else "finish"


def error_or(next_node: str):
    def choose(state: State) -> str:
        return "recover" if state["error"] else next_node

    return choose
