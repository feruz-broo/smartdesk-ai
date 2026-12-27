"""Copy the evaluation cases to LangSmith (Step 19b). Free: no model is called.

python scripts/upload_dataset.py             compare only, change nothing
python scripts/upload_dataset.py --upload    add missing and changed cases, then compare again
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langsmith.utils import LangSmithError

from src import config
from src.eval_dataset import sync
from src.tracing import open_client


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upload", action="store_true", help="change the datasets in LangSmith")
    args = parser.parse_args()

    key = config.get_secrets().langsmith_api_key.get_secret_value()
    if not key:
        print("LANGSMITH_API_KEY is empty in .env")
        return 1
    client = open_client(key)
    complete = True
    try:
        for split, name in config.LANGSMITH_DATASETS.items():
            if args.upload:
                done = sync(client, split, upload=True)
                print(f"{name}: added {len(done.new)}, updated {len(done.changed)}")
            plan = sync(client, split)
            print(
                f"{name}: new {len(plan.new)}, changed {len(plan.changed)}, "
                f"unchanged {plan.unchanged}, only in LangSmith {len(plan.unknown)}"
            )
            complete = complete and not (plan.new or plan.changed or plan.unknown)
    except (LangSmithError, ValueError) as error:
        print(f"PROBLEM: {type(error).__name__}: {str(error)[:200]}")
        return 1
    print("LangSmith has exactly our cases." if complete else "Not the same as evals/.")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
