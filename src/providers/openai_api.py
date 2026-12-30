"""What DeepSeek and Qwen have in common: both speak the OpenAI API format.

DeepSeek is a cloud service, Qwen runs on our own llama-server, but the requests
and replies look the same. So sending, reading and error handling are here, and
each provider only says what is different: address, settings and price.
"""

import queue
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace

from openai import OpenAI

from src import config
from src.providers.base import (
    API_ERRORS,
    ChatResult,
    Health,
    InvokeOptions,
    OnText,
    ProviderError,
    Usage,
    normalize_error,
)

# "200 OK", but the service had to stop in the middle.
BROKEN_FINISH = {
    "insufficient_system_resource": "unavailable",
    "aborted": "unavailable",
    "content_filter": "bad_response",
}


def within(seconds: float, call: Callable, on_text: OnText | None = None):
    """The result of call(), or TimeoutError after `seconds` in total.

    With on_text: call(send), and every text given to send() reaches on_text() in OUR thread.

    The timeout of the `openai` package is not enough: it starts again after every byte, and a
    busy DeepSeek sends an empty line about once a minute, for up to 10 minutes. The late call
    ends in the background; nobody reads its answer.
    """
    outcome, texts, end = {}, queue.SimpleQueue(), object()

    def run() -> None:
        try:
            outcome["value"] = call(texts.put) if on_text else call()
        except Exception as error:  # noqa: BLE001 (raised again below, for the caller)
            outcome["error"] = error
        texts.put(end)

    deadline = time.monotonic() + seconds
    threading.Thread(target=run, daemon=True).start()
    while True:
        try:
            text = texts.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            raise TimeoutError from None
        if text is end:
            break
        if time.monotonic() > deadline:
            raise TimeoutError
        on_text(text)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def read_stream(stream, send: Callable[[str], None]) -> SimpleNamespace:
    """Read a reply that comes in pieces; return it in the shape of a normal one.

    DeepSeek sends the usage with the last piece, llama-server after it, in one without choices.
    """
    text, finish, usage, model = "", None, None, ""
    for chunk in stream:
        model, usage = chunk.model or model, chunk.usage or usage
        if not chunk.choices:
            continue
        finish = chunk.choices[0].finish_reason or finish
        if piece := chunk.choices[0].delta.content:
            text += piece
            send(text)
    # No reason to finish = the connection ended too early, so a part of the answer is missing.
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text), finish_reason=finish or "aborted"
    )
    return SimpleNamespace(model=model, choices=[choice], usage=usage)


class OpenAIProvider:
    name: str
    model: str

    def __init__(self, client: OpenAI | None = None):
        self._client = client  # tests pass a fake; otherwise opened on the first call

    # ---- what each provider fills in ----

    def open_client(self) -> OpenAI:
        """Raise ProviderError if the settings are missing."""
        raise NotImplementedError

    def defaults(self) -> dict:
        """temperature, max_tokens, timeout and extra_body of a normal call."""
        raise NotImplementedError

    def read_usage(self, usage, seconds: float) -> Usage:
        """Tokens and price of one call that took `seconds`."""
        raise NotImplementedError

    # ---- the same for all ----

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = self.open_client()
        return self._client

    def invoke(
        self,
        messages: list[dict],
        options: InvokeOptions | None = None,
        on_text: OnText | None = None,
    ) -> ChatResult:
        """Send messages, return the answer text and token usage. PAID."""
        options = options or InvokeOptions()
        request = {"model": self.model, "messages": messages, **self.defaults()}
        changed = {
            "temperature": options.temperature,
            "max_tokens": options.max_tokens,
            "timeout": options.timeout_seconds,
        }
        request.update({name: value for name, value in changed.items() if value is not None})
        if options.json_mode:
            request["response_format"] = {"type": "json_object"}
        if on_text:
            request.update(stream=True, stream_options={"include_usage": True})

        client = self.client

        def send_request(send: Callable[[str], None] | None = None):
            reply = client.chat.completions.create(**request)
            return read_stream(reply, send) if send else reply

        limit = request["timeout"]  # a number, or httpx.Timeout with a shorter one to connect
        allowed = getattr(limit, "read", limit)
        started = time.perf_counter()
        try:
            response = within(allowed, send_request, on_text)
        except TimeoutError:
            raise ProviderError(self.name, "timeout") from None
        except API_ERRORS as error:
            raise normalize_error(self.name, error) from None  # its text may repeat the request
        seconds = time.perf_counter() - started

        choices = getattr(response, "choices", None)
        if not choices:
            raise ProviderError(self.name, "bad_response")
        if choices[0].finish_reason in BROKEN_FINISH:
            raise ProviderError(self.name, BROKEN_FINISH[choices[0].finish_reason])
        return ChatResult(
            text=(choices[0].message.content or "").strip(),
            model=response.model,
            usage=self.read_usage(response.usage, seconds),
        )

    def health(self) -> Health:
        """Is the API reachable, the key valid and our model offered? No tokens, never raises."""
        started = time.perf_counter()
        problem = ""
        try:
            client = self.client.with_options(timeout=config.HEALTH_TIMEOUT_SECONDS, max_retries=0)
            if self.model not in {model.id for model in client.models.list().data}:
                problem = f"{self.name}: model {self.model} is not offered"
        except ProviderError as error:  # no key or address
            problem = str(error)
        except API_ERRORS as error:
            problem = str(normalize_error(self.name, error))
        return Health(self.name, not problem, time.perf_counter() - started, problem)
