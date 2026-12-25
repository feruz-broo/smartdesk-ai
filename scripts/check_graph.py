"""Run dev cases through the whole graph with the real DeepSeek and Pinecone.

PAID: about $0.001 per message. Run from the project root:
    python scripts/check_graph.py --out evals/results/graph_check_dev.json

Uses temporary databases. A ticket draft is approved, to test the whole path.
Only dev cases can be run; the held-out cases are not read here.
"""

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src import config
from src.chat import ChatService, new_id, run_config
from src.graph.build import build_graph, open_checkpointer
from src.graph.nodes import Deps
from src.tools.tickets import create_ticket, get_ticket

DEFAULT_CASES = ["DEV-25", "DEV-23", "DEV-22", "DEV-08", "DEV-09", "DEV-30"]  # 8 messages


def run_case(case: dict, folder: Path) -> dict:
    tickets = folder / f"{case['id']}-tickets.db"
    deps = Deps(
        create_ticket=partial(create_ticket, path=tickets),
        get_ticket=partial(get_ticket, path=tickets),
    )
    checkpointer = open_checkpointer(folder / f"{case['id']}.db")
    service = ChatService(build_graph(deps, checkpointer))
    thread, user, turns = new_id(), new_id(), []
    for message in case["turns"]:
        reply = service.ask(thread, user, message)
        state = service.graph.get_state(run_config(thread)).values
        turns.append(
            {
                "message": message,
                "intent": state["intent"],
                "query": state["query"],
                "rewritten_query": state["rewritten_query"],
                "chunks": [c["citation_id"] for c in state["retrieved_chunks"]],
                "answer": reply.content,
                "citations": reply.citations,
                "ticket_draft": reply.ticket_draft,
                "tokens": state["token_usage"],
                "cost_usd": reply.cost_usd,
                "error": state["error"],
            }
        )
        if reply.ticket_draft:
            done = service.decide(thread, user, reply.idempotency_key, approve=True)
            turns[-1]["after_approval"] = done.content
    checkpointer.conn.close()
    return {
        "id": case["id"],
        "expected_intent": case["expected_intent"],
        "expected_action": case["expected_action"],
        "turns": turns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    text = (config.EVALS_DIR / "dev_cases.yaml").read_text(encoding="utf-8")
    cases = [case for case in yaml.safe_load(text) if case["id"] in args.cases]
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda case: run_case(case, Path(folder)), cases))

    turns = [turn for result in results for turn in result["turns"]]
    output = json.dumps(results, ensure_ascii=False, indent=2)
    args.out.write_text(output + "\n", encoding="utf-8", newline="\n")
    print(output)
    print(f"Messages: {len(turns)}, cost <= ${sum(turn['cost_usd'] for turn in turns):.5f}")


if __name__ == "__main__":
    main()
