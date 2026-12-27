"""Step 11: check the required user stories with the real DeepSeek and Pinecone.

PAID: about $0.0005 per message, 16 messages (22 with --russian); --repeat multiplies it. Run from the project root:
    python scripts/check_stories.py --out evals/results/user_stories.json --repeat 5

The stories and what is expected are in evals/user_stories.yaml. Uses temporary
databases; LLM replies vary, so --repeat runs every story several times. Each ticket draft is approved twice, and one ticket must be saved.
"""

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from scripts.check_graph import run_case
from src import config
from src.tracing import open_tracing

STEPS_RE = re.compile(r"^\s*1[.)].*^\s*2[.)]", re.MULTILINE | re.DOTALL)
OFFER_RE = re.compile(r"\?|ticket|тикет|заявк", re.IGNORECASE)


NOISE_RE = re.compile(r"\[KB-[^\]]*\]|[*`]")  # citations and bold marks
STEP_RE = re.compile(r"^\s*\d+[.)]\s*(.+)$", re.MULTILINE)
LAST_RESORT_RE = re.compile(r"ticket|manager|заявк|тикет|руководител", re.IGNORECASE)
SAME_STEP = 0.7  # share of common words; chosen on 18 saved answers of the bot


def step_words(answer: str) -> list[set[str]]:
    """The words of every numbered step, without "ask your manager" and "create a ticket":
    offering these again is right."""
    steps = STEP_RE.findall(NOISE_RE.sub("", answer))
    words = [set(re.findall(r"[a-zа-яё0-9-]{4,}", step.lower())) for step in steps]
    return [
        w for step, w in zip(steps, words, strict=True) if w and not LAST_RESORT_RE.search(step)
    ]


def is_same_step(a: set[str], b: set[str]) -> bool:
    """A long step has many usual words by chance, so it is not compared with a short one."""
    short, long = sorted((a, b), key=len)
    return len(long) <= 3 * len(short) and len(a & b) >= SAME_STEP * len(short)


def repeats_advice(answer: str, previous: str | None) -> bool:
    """Is at least half of the advice the same as before, maybe in other words?

    It compares words, not meaning: a step told in completely different words is missed.
    """
    if not previous:
        return False
    old, new = step_words(previous), step_words(answer)
    same = [step for step in new if any(is_same_step(step, other) for other in old)]
    return answer == previous or (bool(new) and len(same) * 2 >= len(new))


def failed_checks(expected: dict, turn: dict, previous_answer: str | None) -> list[str]:
    """Names of the checks this turn did not pass."""
    answer = turn["answer"]
    documents = {citation.split("#")[0] for citation in turn["citations"]}
    draft = json.dumps(turn["ticket_draft"], ensure_ascii=False).lower()
    question = (turn["ticket_question"] or "").lower()
    saved = turn.get("saved_description", "")
    checks = {
        "no error": not turn["error"],
        "intent": turn["intent"] in expected.get("intent", [turn["intent"]]),
        "cites": "cites" not in expected or bool(documents & set(expected["cites"])),
        "steps": not expected.get("steps") or bool(STEPS_RE.search(answer)),
        "query_has": all(word in turn["query"] for word in expected.get("query_has", [])),
        "no_repeat": not expected.get("no_repeat") or not repeats_advice(answer, previous_answer),
        "asks": not expected.get("asks") or bool(OFFER_RE.search(answer)),
        "says": "says" not in expected or any(text in answer for text in expected["says"]),
        "no_sources": not expected.get("no_sources") or not documents,
        "draft_has": all(word.lower() in draft for word in expected.get("draft_has", [])),
        "asks_detail": "asks_detail" not in expected
        or any(word in question for word in expected["asks_detail"]),
        "no_question": not expected.get("no_question") or not question,
        "saved_has": all(word in saved for word in expected.get("saved_has", [])),
        "newer": all(
            old not in answer or re.search(new, answer)
            for old, new in expected.get("newer", {}).items()
        ),
        "russian": not expected.get("russian")
        or len(re.findall("[а-яё]", answer.lower())) > len(re.findall("[a-z]", answer.lower())) / 2,
        # A draft appears only when asked for, and two approvals save one ticket.
        "one ticket": turn["tickets_saved"] == (1 if "draft_has" in expected else 0),
    }
    return [name for name, passed in checks.items() if not passed]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", help="story IDs, for example US-1")
    parser.add_argument("--russian", action="store_true", help="also the Russian stories")
    parser.add_argument("--repeat", type=int, default=1, help="runs of every story")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--provider", choices=("deepseek", "qwen"), default="", help="only this model, no reserve"
    )
    args = parser.parse_args()

    stories = yaml.safe_load((config.EVALS_DIR / "user_stories.yaml").read_text(encoding="utf-8"))
    if args.only:
        stories = [story for story in stories if story["id"] in args.only]
    elif not args.russian:  # English is the main language of the project
        stories = [story for story in stories if not story["id"].endswith("-RU")]
    runs = [(story, run) for run in range(1, args.repeat + 1) for story in stories]

    def play(job: tuple[dict, int], folder: str) -> dict:
        story, run = job
        own_folder = Path(folder) / str(run)
        own_folder.mkdir(exist_ok=True)
        turns = [turn["message"] for turn in story["turns"]]
        case = {**story, "turns": turns}
        return {"run": run, **run_case(case, own_folder, args.provider, tracing)}

    tracing = open_tracing("check_stories")
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda job: play(job, folder), runs))
    tracing.flush()

    passed = Counter()
    for (story, run), result in zip(runs, results, strict=True):
        previous = None
        for expected, turn in zip(story["turns"], result["turns"], strict=True):
            turn["failed_checks"] = failed_checks(expected, turn, previous)
            previous = turn["answer"]
            passed[story["id"], turn["message"]] += not turn["failed_checks"]
            if turn["failed_checks"]:
                print(f"FAIL {story['id']} run {run}: {', '.join(turn['failed_checks'])}")
                print(f"> {turn['message']}\n{turn['answer']}\n")
    text = json.dumps(results, ensure_ascii=False, indent=2)
    args.out.write_text(text + "\n", encoding="utf-8", newline="\n")

    for (story_id, message), count in passed.items():
        print(f"{count}/{args.repeat}  {story_id}: {message}")
    cost = sum(turn["cost_usd"] for result in results for turn in result["turns"])
    print(f"Passed: {passed.total()} of {len(passed) * args.repeat}, cost <= ${cost:.5f}")


if __name__ == "__main__":
    main()
