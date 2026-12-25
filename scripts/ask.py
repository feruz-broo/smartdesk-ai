"""Ask a question: search the knowledge base, answer with DeepSeek, show citations.

Run from the project root (needs PINECONE_API_KEY, DEEPSEEK_API_KEY and the index, Step 3b):
    python scripts/ask.py "How do I fix VPN error 403?"
    python scripts/ask.py "Printer shows paper jam" --category printers

Each run is one paid DeepSeek call, or two if the question had to be rewritten
(about $0.001 or less).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAIError

from src import config
from src.answer import answer_question


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--category", choices=config.KB_CATEGORIES)
    parser.add_argument(
        "--namespace", default=config.PINECONE_NAMESPACE, choices=config.PINECONE_NAMESPACES
    )
    args = parser.parse_args()

    filters = {"category": args.category} if args.category else None
    try:
        answer = answer_question(args.question, filters, namespace=args.namespace)
    except (RuntimeError, OpenAIError) as error:
        sys.exit(f"Cannot answer: {error}")

    print(answer.text)
    if answer.rewritten_query:
        print(f"\nSecond search with: {answer.rewritten_query}")
    print(f"\nCitations: {', '.join(answer.citations) or '-'}")
    if answer.invalid_citations:
        print(f"Removed (not retrieved): {', '.join(answer.invalid_citations)}")
    print(f"Chunks sent to the LLM: {', '.join(answer.chunks_used) or '-'}")
    if answer.model:
        print(
            f"Model: {answer.model}  tokens in/out: "
            f"{answer.prompt_tokens}/{answer.completion_tokens}  "
            f"cost <= ${answer.cost_usd:.5f}"
        )


if __name__ == "__main__":
    main()
