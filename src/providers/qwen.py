"""Qwen4-35B-A3B on our own llama-server (Steps 12-13, docs/qwen_model_card.md).

Written and tested before renting a GPU: tests/fake_llama_server.py plays the
server. It has NOT run against a real server yet (Step 13). The app uses it only
if QWEN_BASE_URL is set.
"""

from urllib.parse import urlparse

import httpx
from openai import OpenAI

from src import config
from src.providers.base import ProviderError, Usage
from src.providers.openai_api import OpenAIProvider

LOCAL_HOSTS = ("localhost", "127.0.0.1")


def is_safe_url(url: str) -> bool:
    """https, or this computer. Plain http would send the key and questions readable by others."""
    parts = urlparse(url)
    return bool(parts.hostname) and (parts.scheme == "https" or parts.hostname in LOCAL_HOSTS)


class QwenProvider(OpenAIProvider):
    name = "qwen"
    model = config.QWEN_MODEL

    def open_client(self) -> OpenAI:
        secrets = config.get_secrets()
        key = secrets.qwen_api_key.get_secret_value()
        if not secrets.qwen_base_url:
            raise ProviderError(self.name, "unavailable", "QWEN_BASE_URL is empty, no server")
        if not is_safe_url(secrets.qwen_base_url):
            raise ProviderError(self.name, "auth", "QWEN_BASE_URL must start with https://")
        if not key:
            raise ProviderError(self.name, "auth", "QWEN_API_KEY is empty, put it in .env")
        return OpenAI(
            api_key=key,
            base_url=secrets.qwen_base_url,
            max_retries=config.QWEN_MAX_RETRIES,
        )

    def defaults(self) -> dict:
        return {
            "temperature": config.QWEN_TEMPERATURE,
            "max_tokens": config.QWEN_MAX_TOKENS,
            "timeout": httpx.Timeout(
                config.QWEN_TIMEOUT_SECONDS, connect=config.QWEN_CONNECT_TIMEOUT_SECONDS
            ),
            # Qwen4 thinks by default; that would eat max_tokens before the answer starts.
            "extra_body": {"chat_template_kwargs": {"enable_thinking": config.QWEN_THINKING}},
        }

    def read_usage(self, usage, seconds: float) -> Usage:
        """Tokens are free, the GPU is rented by the hour: price = time of this call.

        Hours when the GPU waits are not here; they are counted in docs/cost_ledger.csv.
        """
        details = getattr(usage, "prompt_tokens_details", None)
        return Usage(
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cache_hit_tokens=getattr(details, "cached_tokens", 0) or 0,
            cost_usd=seconds / 3600 * config.QWEN_GPU_USD_PER_HOUR,
        )
