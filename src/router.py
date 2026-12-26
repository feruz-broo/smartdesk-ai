"""Which language model gets the next call (Step 14, docs/router.md).

Two different decisions:
- choose(): BEFORE a call, by simple rules (the kind of job, who is paused);
- the reserve model AFTER a failed call: other_than_failed(), never the same model.
  How often that may happen is counted in the graph (MAX_FALLBACKS).

No language model is used here, so routing is free and always explainable.
"""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from src import config
from src.providers.base import ErrorKind, Provider

# helper: find the intent, rewrite a query, draft a ticket. The other two are answers.
JobKind = Literal["helper", "routine", "complex"]


@dataclass(frozen=True)
class Route:
    provider: str
    reason: str


class CircuitBreaker:
    """Like a fuse: after repeated errors a model is left alone for a while.

    Without it every user would wait for the timeout of a dead server.
    One object for the whole app, in memory only.
    """

    # The request itself was the problem, not the service.
    NOT_COUNTED: tuple[ErrorKind, ...] = ("bad_request", "bad_response")
    # Trying again in a second cannot help.
    AT_ONCE: tuple[ErrorKind, ...] = ("auth", "no_balance")

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.failures: dict[str, int] = {}
        self.paused_until: dict[str, float] = {}

    def failed(self, name: str, kind: ErrorKind) -> None:
        if kind in self.NOT_COUNTED:
            return
        self.failures[name] = self.failures.get(name, 0) + 1
        if kind in self.AT_ONCE or self.failures[name] >= config.BREAKER_FAILURES:
            self.paused_until[name] = self.clock() + config.BREAKER_PAUSE_SECONDS

    def worked(self, name: str) -> None:
        self.failures.pop(name, None)
        self.paused_until.pop(name, None)

    def is_paused(self, name: str) -> bool:
        """After the pause the next call is a trial: one more error switches it off again."""
        return self.clock() < self.paused_until.get(name, 0)


class Router:
    def __init__(
        self,
        providers: dict[str, Provider],
        override: str = "",
        breaker: CircuitBreaker | None = None,
    ):
        self.providers = providers
        self.override = override  # for experiments: this model only, no reserve
        self.breaker = breaker or CircuitBreaker()

    def choose(self, kind: JobKind, why: str, failed: list[str]) -> Route | None:
        """Before a call. `failed`: who had an error earlier in this question.

        Better somebody else, but if there is nobody else, the same model may work now.
        """
        return self.choose_reserve(kind, why, failed) or self.choose_reserve(kind, why, [])

    def choose_reserve(self, kind: JobKind, why: str, failed: list[str]) -> Route | None:
        """The first model in the list for this kind of job that can be used now."""
        if self.override:
            usable = self.override in self.providers and self.override not in failed
            return Route(self.override, "chosen by hand (override)") if usable else None
        skipped = []
        for name in config.ROUTES[kind]:
            if name not in self.providers:
                skipped.append(f"{name} is not set up")
            elif name in failed:
                skipped.append(f"{name} failed in this question")
            elif self.breaker.is_paused(name):
                skipped.append(f"{name} is paused after errors")
            else:
                return Route(name, "; ".join([why, *skipped]))
        return None


def answer_kind(question: str, weak_evidence: bool) -> tuple[JobKind, str]:
    """Is this answer routine or complex? Returns the kind and the reason."""
    if weak_evidence:
        return "complex", "weak evidence"
    if len(question) > config.ROUTER_LONG_QUESTION_CHARS:
        return "complex", "long question"
    return "routine", "routine question"


# ---- answers without a model ----------------------------------------------

GREETINGS = {
    "hello": "Hello! Describe your IT problem: VPN, Wi-Fi, email, printers, passwords or software.",
    "привет": "Здравствуйте! Опишите вашу IT-проблему: VPN, Wi-Fi, почта, принтеры, "
    "пароли или программы.",
    "thanks": "You are welcome! Write if you need anything else.",
    "спасибо": "Пожалуйста! Напишите, если понадобится что-то ещё.",
}
SAME_AS = {
    "hello": ("hi", "hey", "hello there", "hi there", "good morning", "good afternoon"),
    "привет": ("здравствуйте", "добрый день", "доброе утро", "добрый вечер"),
    "thanks": ("thank you", "thanks a lot", "thank you very much"),
    "спасибо": ("большое спасибо", "спасибо большое"),
}


def normalize(text: str) -> str:
    """The same question typed a little differently: case, spaces, marks at the end."""
    return re.sub(r"[\s.!?]+$", "", " ".join(text.casefold().split()))


def greeting_reply(message: str) -> str | None:
    """Only if the WHOLE message is a greeting: "Hi, my VPN is down" is a question."""
    text = normalize(message)
    for name, reply in GREETINGS.items():
        if text == name or text in SAME_AS[name]:
            return reply
    return None


@dataclass(frozen=True)
class SavedAnswer:
    text: str
    citation_ids: list[str]
    saved_at: float


class AnswerCache:
    """Answers to exactly the same first question of a chat. In memory, for one hour.

    Only checked answers with citations get here (Nodes.validate). They come from the
    common documents, so there is nothing personal to show to another user.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.saved: dict[str, SavedAnswer] = {}

    def get(self, question: str) -> SavedAnswer | None:
        found = self.saved.get(normalize(question))
        if found and self.clock() - found.saved_at < config.CACHE_SECONDS:
            return found
        return None

    def put(self, question: str, text: str, citation_ids: list[str]) -> None:
        if len(self.saved) >= config.CACHE_MAX_ANSWERS:
            self.saved.clear()  # simple, and rare
        self.saved[normalize(question)] = SavedAnswer(text, citation_ids, self.clock())
