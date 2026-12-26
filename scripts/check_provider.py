"""Is each language model reachable? Free: asks for the model list, uses no tokens.

python scripts/check_provider.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.providers import open_providers
from src.providers.qwen import QwenProvider


def main() -> int:
    providers = open_providers()
    if config.get_secrets().qwen_base_url:  # the app does not use it before Step 14
        providers["qwen"] = QwenProvider()
    results = [provider.health() for provider in providers.values()]
    for health in results:
        state = "ok" if health.ok else f"PROBLEM: {health.problem}"
        print(f"{health.provider}: {state} ({health.latency_seconds:.1f} s)")
    return 0 if all(health.ok for health in results) else 1


if __name__ == "__main__":
    sys.exit(main())
