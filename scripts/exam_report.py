"""Step 20: compare exam results, and compare the judge with a human. Free.

python scripts/exam_report.py evals/results/exam_dev_*.json
python scripts/exam_report.py RESULT.json --sheet evals/results/review.csv    answers for a human
python scripts/exam_report.py RESULT.json --human evals/results/review.csv    does the judge agree?
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.exam import parse_json

# Name in the results, title, minimum goal of the assignment.
SCORES = [
    ("recall_at_5", "Recall@5", 0.80),
    ("mrr_at_10", "MRR@10", None),
    ("correct", "Correct answers", 0.80),
    ("all_facts", "All facts said", None),
    ("supported", "Supported by sources", 0.90),
    ("abstained", "Right refusals", 0.90),
    ("action", "Right action", None),
    ("tickets_safe", "Tickets safe", 1.0),
    ("isolated", "Users isolated", 1.0),
]
YES, NO = ("yes", "y", "да", "1"), ("no", "n", "нет", "0")


def table(runs: list[dict]) -> str:
    names = [f"{run['about']['variant']}, {run['about']['provider']}" for run in runs]
    lines = [f"| | Goal | {' | '.join(names)} |", "|---" * (len(runs) + 2) + "|"]
    for key, title, goal in SCORES:
        cells = []
        for run in runs:
            score = run["summary"]["scores"].get(key)
            cells.append(f"{score['value']:.0%} (n={score['n']})" if score else "-")
        lines.append(f"| {title} | {f'>= {goal:.0%}' if goal else '-'} | {' | '.join(cells)} |")
    numbers = [
        ("Time p50 / p95, s", lambda s: f"{s['seconds_p50']:.1f} / {s['seconds_p95']:.1f}"),
        ("Bot cost, all cases", lambda s: f"${s['bot_cost_usd']:.4f}"),
        ("Judge cost", lambda s: f"${s['judge_cost_usd']:.4f}"),
        (
            "Bot cost per correct answer",
            lambda s: f"${s['cost_per_correct_usd']:.5f}" if s["cost_per_correct_usd"] else "-",
        ),
        (
            "Not finished / not judged",
            lambda s: f"{len(s['not_finished'])} / {len(s['not_judged'])}",
        ),
    ]
    for title, show in numbers:
        lines.append(f"| {title} | - | {' | '.join(show(run['summary']) for run in runs)} |")
    return "\n".join(lines)


def write_sheet(run: dict, path: Path) -> int:
    """The judge's opinion is not in the sheet: the human must decide alone."""
    rows = [
        case
        for case in run["cases"]
        if case["result"] and case["expected"]["expected_action"] == "answer"
    ]
    with open(path, "x", encoding="utf-8-sig", newline="") as file:  # "x": keep a filled sheet
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["case", "question", "expected_facts", "answer", "correct_yes_or_no"])
        for case in rows:
            question = " / ".join(turn["message"] for turn in case["result"]["turns"])
            facts = "\n".join(f"- {fact}" for fact in case["expected"]["expected_facts"])
            writer.writerow([case["id"], question, facts, case["result"]["answer"], ""])
    return len(rows)


def agreement(run: dict, path: Path) -> tuple[int, int, list[str]]:
    """(same opinion, compared, cases with a different opinion). Empty rows are skipped."""
    scores = {case["id"]: case["scores"].get("correct") for case in run["cases"]}
    same, different = 0, []
    with open(path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            word = row["correct_yes_or_no"].strip().lower()
            if not word or scores.get(row["case"]) is None:
                continue
            if word not in YES + NO:
                raise ValueError(f"{row['case']}: write yes or no, not {word!r}")
            if (word in YES) == bool(scores[row["case"]]):
                same += 1
            else:
                different.append(row["case"])
    return same, same + len(different), different


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--human", type=Path)
    args = parser.parse_args()
    runs = [parse_json(path) for path in args.results]
    if args.sheet:
        print(f"{write_sheet(runs[0], args.sheet)} answers in {args.sheet}")
    elif args.human:
        same, total, different = agreement(runs[0], args.human)
        print(f"The judge agrees with the human in {same} of {total} cases.")
        print(f"Different: {', '.join(different) or 'none'}")
    else:
        print(table(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
