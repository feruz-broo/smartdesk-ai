"""Step 20, traffic: what 100, 1,000 and 10,000 questions a month would cost. Free.

python scripts/forecast_costs.py --api-usd 0.0005    measured cost of one question with DeepSeek

GPU numbers are prices from src/config.py, not measurements: the server was not rented yet.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

TRAFFIC = (100, 1_000, 10_000)
HOURS_ALWAYS = 730  # a month
HOURS_OFFICE = 8 * 22  # 8 hours on 22 working days


def monthly(api_usd: float, gpu_usd_per_hour: float) -> list[dict]:
    """GPU: paid by the hour, so the number of questions does not change the price.

    The office variant pays DeepSeek for questions outside office hours; the share is a guess.
    """
    return [
        {
            "questions": questions,
            "api": questions * api_usd,
            "gpu_always": HOURS_ALWAYS * gpu_usd_per_hour,
            "gpu_office": HOURS_OFFICE * gpu_usd_per_hour
            + questions * config.FORECAST_OUTSIDE_OFFICE * api_usd,
        }
        for questions in TRAFFIC
    ]


def break_even(api_usd: float, fixed_usd: float) -> int:
    """Questions a month from which the GPU is cheaper than the API."""
    return round(fixed_usd / api_usd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api-usd", type=float, required=True)
    parser.add_argument("--gpu-usd", type=float, default=config.QWEN_GPU_USD_PER_HOUR)
    args = parser.parse_args()
    print("| Questions a month | DeepSeek API | GPU always on | GPU 8 h x 22 days + API |")
    print("|---|---|---|---|")
    for row in monthly(args.api_usd, args.gpu_usd):
        print(
            f"| {row['questions']:,} | ${row['api']:.2f} | ${row['gpu_always']:.2f} "
            f"| ${row['gpu_office']:.2f} |"
        )
    # The office server saves only the API cost of the questions it answers itself.
    saved = args.api_usd * (1 - config.FORECAST_OUTSIDE_OFFICE)
    always = break_even(args.api_usd, HOURS_ALWAYS * args.gpu_usd)
    office = break_even(saved, HOURS_OFFICE * args.gpu_usd)
    print(f"Break-even: always on {always:,} questions a month, office hours {office:,}")


if __name__ == "__main__":
    main()
