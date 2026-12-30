"""Step 20: the exam. Runs cases through the whole bot and grades them (docs/evaluation.md).

PAID: about $0.001 per case (bot + judge). Uses 1-2 of the 500 free rerank requests per case
with --variant app. Every run becomes an experiment in LangSmith.

python scripts/run_exam.py --variant app --max-usd 0.02 --out evals/results/exam_dev_app.json
    [--cases DEV-01 DEV-08] [--provider deepseek|qwen] [--chunks 3]
python scripts/run_exam.py --final ...    the 40 held-out cases: only after all tuning is over
"""

import argparse
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langsmith import Client

from src import config
from src.eval_dataset import sync
from src.exam import SEARCHES, ExamStopped, grade, judge, needs_judge, run_case, summarize
from src.providers import open_providers
from src.providers.base import Provider, ProviderError
from src.tracing import NestedTracing, open_client, settings


class Exam:
    """The two functions LangSmith calls for every case, and the records of the run."""

    def __init__(
        self, judge_model: Provider, max_usd: float, client: Client | None = None, **options
    ):
        self.judge_model = judge_model
        self.max_usd = max_usd
        self.options = options  # for run_case
        self.tracing = NestedTracing(client)
        self.lock = threading.Lock()
        self.spent = 0.0
        self.stopped = ""
        self.records: list[dict] = []

    def answer(self, inputs: dict) -> dict:
        """The bot gets only the messages (and the fault to simulate), never the right answer."""
        if self.stopped:
            raise ExamStopped(self.stopped)
        if self.spent >= self.max_usd:
            raise ExamStopped(f"the limit of ${self.max_usd} is reached")
        try:
            result = run_case(inputs, tracing=self.tracing, **self.options)
        except ExamStopped as problem:
            self.stopped = str(problem)  # the other cases would fail in the same way
            raise
        self.pay(result["cost_usd"])
        return result

    def score(self, run, example) -> dict:
        expected, result = example.outputs, run.outputs if not run.error else None
        verdict, cost, scores = None, 0.0, {}
        if result:
            if needs_judge(expected):
                turns, facts = example.inputs["turns"], expected["expected_facts"]
                try:
                    verdict, cost = judge(self.judge_model, turns, result, facts)
                except ProviderError as problem:
                    verdict = {"error": problem.kind}
                self.pay(cost)
            scores = grade(expected, result, verdict)
        record = {
            "id": example.metadata["case_id"],
            "kind": example.metadata["kind"],
            "expected": expected,
            "result": result,
            "problem": run.error,
            "verdict": verdict,
            "judge_cost_usd": cost,
            "scores": scores,
        }
        with self.lock:
            self.records.append(record)
        return {"results": [{"key": name, "score": value} for name, value in scores.items()]}

    def pay(self, usd: float) -> None:
        with self.lock:
            self.spent += usd


def save(path: Path, about: dict, exam: Exam) -> dict:
    cases = sorted(exam.records, key=lambda record: record["id"])
    summary = summarize(cases)
    data = {"about": about, "summary": summary, "cases": cases}
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=SEARCHES, required=True)
    parser.add_argument("--provider", choices=("deepseek", "qwen"), default="")
    parser.add_argument("--cases", nargs="+", help="only these dev cases")
    parser.add_argument(
        "--chunks",
        type=int,
        choices=(3, 4, 5, 6),
        default=config.ANSWER_MAX_CHUNKS,
        help="search results for the answer, to compare the cost (docs/costs.md)",
    )
    parser.add_argument("--final", action="store_true", help="the 40 held-out cases")
    parser.add_argument("--max-usd", type=float, required=True, help="no new case above this")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.final and args.chunks != config.ANSWER_MAX_CHUNKS:
        parser.error("the final exam uses the settings of the app")
    config.ANSWER_MAX_CHUNKS = args.chunks  # this program only; settings() records it
    split = "heldout" if args.final else "dev"
    commit = settings()["commit"]
    if args.final and args.cases:
        parser.error("the final exam is always all 40 cases")
    if args.final and (commit == "unknown" or commit.endswith("-dirty")):
        parser.error("commit all changes first: the final result must belong to one version")
    if args.out.exists():
        parser.error(f"{args.out} exists; results are never overwritten")

    client = open_client(config.get_secrets().langsmith_api_key.get_secret_value())
    plan = sync(client, split)
    if plan.new or plan.changed or plan.unknown:
        parser.error("the dataset differs from evals/: python scripts/upload_dataset.py")
    examples = [
        example
        for example in client.list_examples(dataset_name=config.LANGSMITH_DATASETS[split])
        if not args.cases or example.metadata["case_id"] in args.cases
    ]
    exam = Exam(
        open_providers()["deepseek"],
        args.max_usd,
        client,
        variant=args.variant,
        override=args.provider,
    )
    about = {
        **settings(),
        "split": split,
        "variant": args.variant,
        "provider": args.provider or "router",
        "qwen_connected": bool(config.get_secrets().qwen_base_url),
        "judge": config.DEEPSEEK_MODEL,
    }
    try:
        results = client.evaluate(
            exam.answer,
            data=examples,
            evaluators=[exam.score],
            experiment_prefix=f"{args.variant}-{about['provider']}",
            metadata=about,
            max_concurrency=config.EXAM_WORKERS,
        )
        about["experiment"] = results.experiment_name
    finally:  # paid answers are saved also if LangSmith fails at the end
        summary = save(args.out, about, exam)
        client.flush(timeout=20)
    print(json.dumps(summary, indent=2))
    if exam.stopped:
        print(f"STOPPED: {exam.stopped}. These numbers must not be used.")
    return 1 if summary["not_finished"] or summary["not_judged"] else 0


if __name__ == "__main__":
    sys.exit(main())
