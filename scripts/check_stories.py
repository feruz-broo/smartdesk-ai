"""Step 11: check the required user stories with the real DeepSeek and Pinecone.

PAID: about $0.001 per message, 13 messages. Run from the project root:
    python scripts/check_stories.py --out evals/results/user_stories.json

The stories and what is expected are in evals/user_stories.yaml. Uses temporary
databases; each ticket draft is approved twice, and one ticket must be saved.
"""

import argparse
import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from scripts.check_graph import run_case
from src import config

STEPS_RE = re.compile(r"^\s*1[.)].*^\s*2[.)]", re.MULTILINE | re.DOTALL)
OFFER_RE = re.compile(r"\?|ticket|тикет|заявк", re.IGNORECASE)


def failed_checks(expected: dict, turn: dict, previous_answer: str | None) -> list[str]:
    """Names of the checks this turn did not pass."""
    answer = turn["answer"]
    documents = {citation.split("#")[0] for citation in turn["citations"]}
    draft = json.dumps(turn["ticket_draft"], ensure_ascii=False).lower()
    checks = {
        "no error": not turn["error"],
        "intent": turn["intent"] in expected.get("intent", [turn["intent"]]),
        "cites": "cites" not in expected or bool(documents & set(expected["cites"])),
        "steps": not expected.get("steps") or bool(STEPS_RE.search(answer)),
        "query_has": all(word in turn["query"] for word in expected.get("query_has", [])),
        "no_repeat": not expected.get("no_repeat") or answer != previous_answer,
        "asks": not expected.get("asks") or bool(OFFER_RE.search(answer)),
        "says": "says" not in expected or any(text in answer for text in expected["says"]),
        "no_sources": not expected.get("no_sources") or not documents,
        "draft_has": all(word.lower() in draft for word in expected.get("draft_has", [])),
        # A draft appears only when asked for, and two approvals save one ticket.
        "one ticket": turn["tickets_saved"] == (1 if "draft_has" in expected else 0),
    }
    return [name for name, passed in checks.items() if not passed]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", help="story IDs, for example US-1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    stories = yaml.safe_load((config.EVALS_DIR / "user_stories.yaml").read_text(encoding="utf-8"))
    stories = [story for story in stories if not args.only or story["id"] in args.only]
    cases = [{**story, "turns": [t["message"] for t in story["turns"]]} for story in stories]
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=7) as pool:
        results = list(pool.map(lambda case: run_case(case, Path(folder)), cases))

    failures = 0
    for story, result in zip(stories, results, strict=True):
        previous = None
        for expected, turn in zip(story["turns"], result["turns"], strict=True):
            turn["failed_checks"] = failed_checks(expected, turn, previous)
            previous = turn["answer"]
            failures += bool(turn["failed_checks"])
            mark = "FAIL " + ", ".join(turn["failed_checks"]) if turn["failed_checks"] else "ok"
            print(f"\n[{result['id']}] {mark}\n> {turn['message']}\n{turn['answer']}")
            if turn["ticket_draft"]:
                print(json.dumps(turn["ticket_draft"], ensure_ascii=False, indent=2))
                print(turn["after_approval"])
    turns = [turn for result in results for turn in result["turns"]]
    text = json.dumps(results, ensure_ascii=False, indent=2)
    args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    cost = sum(turn["cost_usd"] for turn in turns)
    print(f"\nPassed: {len(turns) - failures} of {len(turns)} messages, cost <= ${cost:.5f}")


if __name__ == "__main__":
    main()
