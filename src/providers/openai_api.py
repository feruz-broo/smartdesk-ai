"""What DeepSeek and Qwen have in common: both speak the OpenAI API format.

DeepSeek is a cloud service, Qwen runs on our own llama-server, but the requests
and replies look the same. So sending, reading and error handling are here, and
each provider only says what is different: address, settings and price.
"""

import time

from openai import OpenAI

from src import config
from src.providers.base import (
    API_ERRORS,
    ChatResult,
    Health,
    InvokeOptions,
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

    def invoke(self, messages: list[dict], options: InvokeOptions | None = None) -> ChatResult:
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

        client = self.client
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(**request)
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
