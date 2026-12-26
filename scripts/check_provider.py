"""Is each language model reachable? Free: asks for the model list, uses no tokens.

python scripts/check_provider.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.providers import open_providers


def main() -> int:
    results = [provider.health() for provider in open_providers().values()]
    for health in results:
        state = "ok" if health.ok else f"PROBLEM: {health.problem}"
        print(f"{health.provider}: {state} ({health.latency_seconds:.1f} s)")
    return 0 if all(health.ok for health in results) else 1


if __name__ == "__main__":
    sys.exit(main())
