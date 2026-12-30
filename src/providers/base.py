"""One interface for every language model (Step 10, docs/providers.md).

The graph knows only this file. Each provider (DeepSeek now, Qwen in Step 13)
hides its own API behind the same two methods:

    invoke(messages, options) -> ChatResult   or raises ProviderError
                                 on_text: also shows the text while it is being written
    health()                  -> Health       never raises
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import openai


@dataclass(frozen=True)
class Usage:
    """Tokens and price of one call. The provider fills in the price: each has its own."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0  # part of prompt_tokens that the provider had cached
    cost_usd: float = 0.0


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str
    usage: Usage


@dataclass(frozen=True)
class InvokeOptions:
    """Settings of one call. None = the provider's default from src/config.py."""

    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None
    json_mode: bool = False  # the prompt must also ask for JSON


@dataclass(frozen=True)
class Health:
    provider: str
    ok: bool
    latency_seconds: float
    problem: str = ""  # safe to show; empty if ok


ErrorKind = Literal[
    "timeout", "unavailable", "rate_limit", "auth", "no_balance", "bad_request", "bad_response"
]

ERROR_TEXT: dict[ErrorKind, str] = {
    "timeout": "the model did not answer in time",
    "unavailable": "the model service is not reachable or overloaded",
    "rate_limit": "too many requests, try again in a minute",
    "auth": "the API key is missing or wrong",
    "no_balance": "the account has no money left",
    "bad_request": "the request was refused",
    "bad_response": "the reply could not be used",
}


class ProviderError(RuntimeError):
    """The same error for all providers. The text is safe to show to the user.

    It never contains the provider's own message, which may repeat the question
    or a part of the key.
    """

    def __init__(self, provider: str, kind: ErrorKind, detail: str = ""):
        self.provider = provider
        self.kind = kind
        super().__init__(f"{provider}: {detail or ERROR_TEXT[kind]} ({kind}).")


# Gets all the text that is written so far, not only the new piece. It is not checked yet.
OnText = Callable[[str], None]


class Provider(Protocol):
    name: str

    def invoke(
        self,
        messages: list[dict],
        options: InvokeOptions | None = None,
        on_text: OnText | None = None,
    ) -> ChatResult: ...

    def health(self) -> Health: ...


# What the `openai` package can raise, plus a reply body that is not JSON.
API_ERRORS = (openai.OpenAIError, json.JSONDecodeError)

STATUS_KINDS: dict[int, ErrorKind] = {
    401: "auth",
    402: "no_balance",
    403: "auth",
    408: "timeout",
    429: "rate_limit",
    504: "timeout",
}


def normalize_error(provider: str, error: Exception) -> ProviderError:
    """Turn an error of an OpenAI-compatible API into a ProviderError."""
    kind: ErrorKind = "bad_response"
    if isinstance(error, openai.APITimeoutError):  # before its parent, APIConnectionError
        kind = "timeout"
    elif isinstance(error, openai.APIConnectionError):
        kind = "unavailable"
    elif isinstance(error, openai.APIStatusError):
        other = "unavailable" if error.status_code >= 500 else "bad_request"
        kind = STATUS_KINDS.get(error.status_code, other)
    return ProviderError(provider, kind)
