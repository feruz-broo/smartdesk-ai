"""Step 21: what the project has cost, and what one right answer costs (docs/costs.md). Free.

python scripts/cost_report.py              the ledger: money by service
python scripts/cost_report.py --monthly    100 / 1,000 / 10,000 questions a month, break-even
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

LEDGER = Path("docs/cost_ledger.csv")
TRAFFIC = (100, 1_000, 10_000)  # questions a month, from the assignment
HOURS_ALWAYS = 730  # a month
HOURS_OFFICE = 8 * 22  # 8 hours on 22 working days


def by_service(rows: list[dict]) -> dict[str, float]:
    total = defaultdict(float)
    for row in rows:
        total[row["service"]] += float(row["subtotal"])
    return dict(total)


def break_even(fixed_usd: float, api_usd: float, helper_usd: float) -> float | None:
    """Questions a month from which the GPU pays for itself; None = never.

    `helper_usd`: what a question still costs at DeepSeek when Qwen writes the answer.
    """
    saved = api_usd - helper_usd
    return fixed_usd / saved if saved > 0 else None


def per_right_answer(month_usd: float, questions: int, right_share: float) -> float:
    return month_usd / (questions * right_share)


def monthly(questions: int, api: float, helper: float, gpu: float, outside: float) -> list[float]:
    """Month prices: DeepSeek only; Qwen always on; Qwen in office hours, DeepSeek outside."""
    office = questions * ((1 - outside) * helper + outside * api)
    return [
        questions * api,
        HOURS_ALWAYS * gpu + questions * helper,
        HOURS_OFFICE * gpu + office,
    ]


def monthly_table() -> str:
    api, helper = config.COST_PER_QUESTION_USD, config.COST_PER_QUESTION_WITH_QWEN_USD
    outside = config.FORECAST_OUTSIDE_OFFICE
    gpu = config.QWEN_GPU_USD_PER_HOUR
    lines = [
        "| Questions a month | DeepSeek only | Qwen always on + DeepSeek | Qwen in office hours |",
        "|---|---|---|---|",
    ]
    for questions in TRAFFIC:
        cells = [
            f"${usd:.2f} (${per_right_answer(usd, questions, config.EXAM_RIGHT_SHARE):.4f})"
            for usd in monthly(questions, api, helper, gpu, outside)
        ]
        lines.append(f"| {questions:,} | {' | '.join(cells)} |")
    lines.append("In brackets: cost of one right answer.")
    for name, hours, share in (
        ("always on", HOURS_ALWAYS, 1.0),
        ("office hours", HOURS_OFFICE, 1 - outside),
    ):
        questions = break_even(hours * gpu, api, helper)
        if questions is None:
            lines.append(f"Break-even, {name}: never, the GPU saves nothing per question")
            continue
        capacity = hours * 3600 / config.QWEN_SECONDS_PER_QUESTION
        lines.append(
            f"Break-even, {name}: {questions / share:,.0f} questions a month; "
            f"the server can answer at most {capacity / share:,.0f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--monthly", action="store_true")
    args = parser.parse_args()
    if args.monthly:
        print(monthly_table())
        return
    with open(LEDGER, encoding="utf-8", newline="") as file:
        totals = by_service(list(csv.DictReader(file)))
    print("| Service | Paid |\n|---|---|")
    for service, usd in sorted(totals.items(), key=lambda item: -item[1]):
        print(f"| {service} | ${usd:.2f} |")
    print(f"| **Total** | **${sum(totals.values()):.2f}** |")


if __name__ == "__main__":
    main()
