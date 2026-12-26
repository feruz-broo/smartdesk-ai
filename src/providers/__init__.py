"""Language model providers behind one interface (src/providers/base.py)."""

from src import config
from src.providers.base import Provider
from src.providers.deepseek import DeepSeekProvider
from src.providers.qwen import QwenProvider


def open_providers() -> dict[str, Provider]:
    """Providers by name. No network until the first call. Qwen only if it has an address."""
    providers: dict[str, Provider] = {DeepSeekProvider.name: DeepSeekProvider()}
    if config.get_secrets().qwen_base_url:
        providers[QwenProvider.name] = QwenProvider()
    return providers
