"""DeepSeek behind the common provider interface (Step 10).

DeepSeek speaks the OpenAI API format, so we use the `openai` package with
DeepSeek's base_url.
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

# DeepSeek answers "200 OK" with these if it had to stop in the middle.
BROKEN_FINISH = {
    "insufficient_system_resource": "unavailable",
    "aborted": "unavailable",
    "content_filter": "bad_response",
}


def cost_usd(prompt_tokens: int, completion_tokens: int, cache_hit_tokens: int) -> float:
    """Upper-bound cost at peak prices (config.DEEPSEEK_PRICE_*)."""
    miss = prompt_tokens - cache_hit_tokens
    return (
        cache_hit_tokens * config.DEEPSEEK_PRICE_INPUT_CACHE_HIT_PER_M
        + miss * config.DEEPSEEK_PRICE_INPUT_CACHE_MISS_PER_M
        + completion_tokens * config.DEEPSEEK_PRICE_OUTPUT_PER_M
    ) / 1_000_000


def read_usage(usage) -> Usage:
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    cached = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
    return Usage(prompt, completion, cached, cost_usd(prompt, completion, cached))


class DeepSeekProvider:
    name = "deepseek"

    def __init__(self, client: OpenAI | None = None):
        self._client = client  # tests pass a fake; otherwise opened on the first call

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            key = config.get_secrets().deepseek_api_key.get_secret_value()
            if not key:
                raise ProviderError(self.name, "auth", "DEEPSEEK_API_KEY is empty, put it in .env")
            self._client = OpenAI(
                api_key=key,
                base_url=config.DEEPSEEK_BASE_URL,
                timeout=config.DEEPSEEK_TIMEOUT_SECONDS,
                max_retries=config.DEEPSEEK_MAX_RETRIES,
            )
        return self._client

    def invoke(self, messages: list[dict], options: InvokeOptions | None = None) -> ChatResult:
        """Send messages, return the answer text and token usage. PAID."""
        options = options or InvokeOptions()

        def pick(value, default):
            return default if value is None else value

        request = {
            "model": config.DEEPSEEK_MODEL,
            "messages": messages,
            "temperature": pick(options.temperature, config.DEEPSEEK_TEMPERATURE),
            "max_tokens": pick(options.max_tokens, config.DEEPSEEK_MAX_TOKENS),
            "timeout": pick(options.timeout_seconds, config.DEEPSEEK_TIMEOUT_SECONDS),
            "extra_body": {"thinking": {"type": config.DEEPSEEK_THINKING}},
        }
        if options.json_mode:
            request["response_format"] = {"type": "json_object"}

        try:
            response = self.client.chat.completions.create(**request)
        except API_ERRORS as error:
            raise normalize_error(self.name, error) from None  # its text may repeat the request

        choices = getattr(response, "choices", None)
        if not choices:
            raise ProviderError(self.name, "bad_response")
        if choices[0].finish_reason in BROKEN_FINISH:
            raise ProviderError(self.name, BROKEN_FINISH[choices[0].finish_reason])
        return ChatResult(
            text=(choices[0].message.content or "").strip(),
            model=response.model,
            usage=read_usage(response.usage),
        )

    def health(self) -> Health:
        """Is the API reachable, the key valid and our model offered? Free: no tokens.

        It does not see an empty balance: that shows only on a real call.
        """
        started = time.perf_counter()
        problem = ""
        try:
            client = self.client.with_options(timeout=config.HEALTH_TIMEOUT_SECONDS, max_retries=0)
            if config.DEEPSEEK_MODEL not in {model.id for model in client.models.list().data}:
                problem = f"{self.name}: model {config.DEEPSEEK_MODEL} is not offered"
        except ProviderError as error:  # no key
            problem = str(error)
        except API_ERRORS as error:
            problem = str(normalize_error(self.name, error))
        return Health(self.name, not problem, time.perf_counter() - started, problem)
