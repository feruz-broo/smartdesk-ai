"""Fakes for the graph tests: no network, no keys, no cost."""

import json

from src.graph.nodes import Deps
from src.graph.prompts import CLASSIFY_PROMPT, SUMMARY_PROMPT, TICKET_PROMPT
from src.providers.base import ChatResult, Usage
from src.retrieval.rewrite import REWRITE_PROMPT
from src.tools.tickets import create_ticket, get_ticket
from tests.test_rewrite import result

CID = "KB-VPN-002#000"
DRAFT = {
    "subject": "Toner is empty",
    "description": "PRN-2F-01 has no toner.",
    "category": "printers",
    "priority": "medium",
}


class FakeProvider:
    """A provider whose invoke() is any function of the messages. Writes one letter at a time."""

    def __init__(self, llm):
        self.llm = llm

    def invoke(self, messages, options=None, on_text=None):
        reply = self.llm(messages)
        if on_text:
            for end in range(1, len(reply.text) + 1):
                on_text(reply.text[:end])
        return reply


class World:
    """Everything outside the graph. Change the fields to set up a situation."""

    def __init__(self, tmp_path):
        self.tickets_db = tmp_path / "tickets.db"
        self.intent = {"intent": "knowledge"}  # classify reply: dict, text or exception
        self.scores = [0.9]  # best score of each search, in order; None = nothing found
        self.rewrite = "account lockout"
        self.answer = f"Reconnect [{CID}]."
        self.draft = DRAFT
        self.summary = "User: VPN fails.\nAssistant: advised to reconnect."
        self.calls = []  # which LLM jobs ran, in order
        self.prompts = []
        self.queries = []

    def llm(self, messages):
        jobs = {
            CLASSIFY_PROMPT: "intent",
            REWRITE_PROMPT: "rewrite",
            TICKET_PROMPT: "draft",
            SUMMARY_PROMPT: "summary",
        }
        job = jobs.get(messages[0]["content"], "answer")
        self.calls.append(job)
        self.prompts.append(messages[-1]["content"])
        reply = getattr(self, job)
        if isinstance(reply, Exception):
            raise reply
        text = json.dumps(reply) if isinstance(reply, dict) else reply
        return ChatResult(text=text, model="fake", usage=Usage(100, 10, cost_usd=0.00004))

    def search(self, query):
        self.queries.append(query)
        found = self.scores.pop(0)
        if isinstance(found, Exception):
            raise found
        return result(query, found, CID)

    def deps(self, **changes):
        return Deps(
            **{
                "search": self.search,
                "providers": {"deepseek": FakeProvider(self.llm)},
                "override": "",
                "create_ticket": lambda **kw: create_ticket(**kw, path=self.tickets_db),
                "get_ticket": lambda tid, **kw: get_ticket(tid, **kw, path=self.tickets_db),
                **changes,
            }
        )
