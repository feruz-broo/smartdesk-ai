"""DeepSeek behind the common provider interface (Step 10).

health() does not see an empty balance: that shows only on a real call.
"""

from openai import OpenAI

from src import config
from src.providers.base import ProviderError, Usage
from src.providers.openai_api import OpenAIProvider


def cost_usd(prompt_tokens: int, completion_tokens: int, cache_hit_tokens: int) -> float:
    """Upper-bound cost at peak prices (config.DEEPSEEK_PRICE_*)."""
    miss = prompt_tokens - cache_hit_tokens
    return (
        cache_hit_tokens * config.DEEPSEEK_PRICE_INPUT_CACHE_HIT_PER_M
        + miss * config.DEEPSEEK_PRICE_INPUT_CACHE_MISS_PER_M
        + completion_tokens * config.DEEPSEEK_PRICE_OUTPUT_PER_M
    ) / 1_000_000


class DeepSeekProvider(OpenAIProvider):
    name = "deepseek"
    model = config.DEEPSEEK_MODEL

    def open_client(self) -> OpenAI:
        key = config.get_secrets().deepseek_api_key.get_secret_value()
        if not key:
            raise ProviderError(self.name, "auth", "DEEPSEEK_API_KEY is empty, put it in .env")
        return OpenAI(
            api_key=key,
            base_url=config.DEEPSEEK_BASE_URL,
            timeout=config.DEEPSEEK_TIMEOUT_SECONDS,
            max_retries=config.DEEPSEEK_MAX_RETRIES,
        )

    def defaults(self) -> dict:
        return {
            "temperature": config.DEEPSEEK_TEMPERATURE,
            "max_tokens": config.DEEPSEEK_MAX_TOKENS,
            "timeout": config.DEEPSEEK_TIMEOUT_SECONDS,
            "extra_body": {"thinking": {"type": config.DEEPSEEK_THINKING}},
        }

    def read_usage(self, usage, seconds: float) -> Usage:
        """The price depends on tokens, not on time."""
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        cached = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
        return Usage(prompt, completion, cached, cost_usd(prompt, completion, cached))
