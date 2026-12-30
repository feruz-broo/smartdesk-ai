"""Check the chat summary and the live answers with the real DeepSeek and Pinecone.

PAID: about $0.02 with --repeat 2 and up to 44 rerank requests; --only summary is a half. Run from the project root:
    python scripts/check_long_chat.py --out evals/results/long_chat.json --repeat 2

Plays the same 12 messages with the summary and with the whole chat sent every time. The last
message asks for a ticket about the FIRST problem, so the bot must still know it. No ticket is saved.
"""

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.chat import ChatService, new_id, run_config
from src.graph.build import build_graph, open_checkpointer

CHAT = [
    "Kestrel Connect shows VPN-502 when I work from Hamburg. What does it mean?",
    "I waited and tried again, it did not help.",
    "Different question: how big can my mailbox be?",
    "And how large can an attachment be?",
    "How do I add an office printer?",
    "The printer shows PRN-401 when I release my print job.",
    "How do I connect my own phone to the office Wi-Fi?",
    "How many devices can I register?",
    "What is the minimum length for a password?",
    "Does it expire?",
    "How do I request a program that is not in Company Portal?",
    "Open a ticket about the first problem I told you about.",
]
FIRST_PROBLEM = ("vpn-502", "hamburg")  # must be in the draft
WHOLE_CHAT = 1000  # so many messages never come together, so no summary is made


def play(max_usd: float) -> dict:
    turns, spent = [], 0.0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        checkpointer = open_checkpointer(Path(folder) / "chat.db")
        service = ChatService(build_graph(checkpointer=checkpointer))
        user, thread = new_id(), new_id()
        for message in CHAT:
            if spent >= max_usd:
                raise SystemExit(f"Stopped: this chat has already cost ${spent:.4f}")
            shown, started = [], time.perf_counter()

            def on_text(text: str, shown=shown, started=started) -> None:
                shown.append((round(time.perf_counter() - started, 2), text))

            reply = service.ask(thread, user, message, on_text=on_text)
            seconds = round(time.perf_counter() - started, 2)
            state = service.graph.get_state(run_config(thread)).values
            spent += reply.cost_usd
            turns.append(
                {
                    "message": message,
                    "intent": state["intent"],
                    "answer": reply.content,
                    "error": state["error"],
                    "search_mode": (state["search_result"] or {}).get("mode"),
                    "seconds": seconds,
                    "first_text_seconds": shown[0][0] if shown else None,
                    "parts_shown": len(shown),
                    "parts_are_beginnings": all(reply.content.startswith(t) for _, t in shown),
                    "summary": state.get("summary", ""),
                    "llm_calls": state["llm_calls"],
                    "cost_usd": reply.cost_usd,
                    "ticket_draft": reply.ticket_draft,
                }
            )
        if reply.ticket_draft:
            service.decide(thread, user, reply.idempotency_key, approve=False)
        checkpointer.conn.close()
    draft = json.dumps(turns[-1]["ticket_draft"] or {}).lower()
    return {"turns": turns, "first_problem_in_draft": all(w in draft for w in FIRST_PROBLEM)}


def summarize(chats: list[dict]) -> dict:
    turns = [turn for chat in chats for turn in chat["turns"]]
    memory = [
        c for t in turns for c in t["llm_calls"] if c["job"] in ("summary", "intent", "draft")
    ]
    live = [t for t in turns if t["first_text_seconds"] is not None]
    return {
        "chats": len(chats),
        "first_problem_in_draft": sum(chat["first_problem_in_draft"] for chat in chats),
        "summary_calls": sum(c["job"] == "summary" for c in memory),
        "input_tokens_of_memory_jobs": sum(c["prompt_tokens"] for c in memory),
        "cost_of_memory_jobs_usd": round(sum(c["cost_usd"] for c in memory), 6),
        "cost_usd": round(sum(t["cost_usd"] for t in turns), 6),
        "errors": sum(bool(t["error"]) for t in turns),
        "live_answers": len(live),
        "first_text_seconds_p50": median(t["first_text_seconds"] for t in live),
        "whole_answer_seconds_p50": median(t["seconds"] for t in live),
        "parts_are_beginnings": all(t["parts_are_beginnings"] for t in live),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--only", choices=("summary", "whole_chat"))
    parser.add_argument("--max-usd", type=float, default=0.04, help="for all chats together")
    args = parser.parse_args()
    modes = {"summary": config.SUMMARY_AFTER_MESSAGES, "whole_chat": WHOLE_CHAT}
    if args.only:
        modes = {args.only: modes[args.only]}
    limit = args.max_usd / (len(modes) * args.repeat)
    result = {}
    for name, after in modes.items():
        config.SUMMARY_AFTER_MESSAGES = after
        with ThreadPoolExecutor(args.repeat) as pool:
            chats = list(pool.map(lambda _: play(limit), range(args.repeat)))
        result[name] = {"totals": summarize(chats), "chats": chats}
        print(name, json.dumps(result[name]["totals"], indent=1))
    text = json.dumps(result, ensure_ascii=False, indent=1)
    args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
