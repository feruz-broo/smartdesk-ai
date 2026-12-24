"""Minimal DeepSeek client for Step 3d (the full provider interface comes in Step 10).

DeepSeek speaks the OpenAI API format, so we use the `openai` package with
DeepSeek's base_url. One function: chat(messages) -> text + token usage.
"""

from dataclasses import dataclass

from openai import OpenAI

from src import config


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0  # part of prompt_tokens that DeepSeek had cached

    @property
    def cost_usd(self) -> float:
        """Upper-bound cost at peak prices (config.DEEPSEEK_PRICE_*)."""
        miss = self.prompt_tokens - self.cache_hit_tokens
        return (
            self.cache_hit_tokens * config.DEEPSEEK_PRICE_INPUT_CACHE_HIT_PER_M
            + miss * config.DEEPSEEK_PRICE_INPUT_CACHE_MISS_PER_M
            + self.completion_tokens * config.DEEPSEEK_PRICE_OUTPUT_PER_M
        ) / 1_000_000


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str
    usage: Usage


def open_client() -> OpenAI:
    key = config.get_secrets().deepseek_api_key.get_secret_value()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is empty: put it in .env")
    return OpenAI(
        api_key=key,
        base_url=config.DEEPSEEK_BASE_URL,
        timeout=config.DEEPSEEK_TIMEOUT_SECONDS,
        max_retries=config.DEEPSEEK_MAX_RETRIES,
    )


def chat(messages: list[dict], client: OpenAI | None = None) -> ChatResult:
    """Send messages, return the answer text and token usage."""
    client = client or open_client()
    response = client.chat.completions.create(
        model=config.DEEPSEEK_MODEL,
        messages=messages,
        temperature=config.DEEPSEEK_TEMPERATURE,
        max_tokens=config.DEEPSEEK_MAX_TOKENS,
        extra_body={"thinking": {"type": config.DEEPSEEK_THINKING}},
    )
    usage = response.usage
    return ChatResult(
        text=(response.choices[0].message.content or "").strip(),
        model=response.model,
        usage=Usage(
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cache_hit_tokens=getattr(usage, "prompt_cache_hit_tokens", 0) or 0,
        ),
    )
