"""Language model providers behind one interface (src/providers/base.py)."""

from src.providers.base import Provider
from src.providers.deepseek import DeepSeekProvider


def open_providers() -> dict[str, Provider]:
    """All providers by name. No network and no key needed until the first call."""
    return {DeepSeekProvider.name: DeepSeekProvider()}
