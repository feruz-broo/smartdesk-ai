# Reranking (Step 7)

## What happens

1. Hybrid search finds 20 candidate chunks (the plan allows 15–25).
2. The reranker reads the question together with each chunk and scores the pair from 0 to 1.
3. The best 5 chunks go to the LLM (the plan allows 3–6).

Code: `src/retrieval/rerank.py`, `search_knowledge_base_reranked` in `src/tools/search_knowledge_base.py`.

## Model: Pinecone `bge-reranker-v2-m3`

- The only reranker that both Pinecone pages list for the free Starter plan. It is multilingual, and it needs no new key or service.
- A local cross-encoder would need PyTorch, which is heavy for the Streamlit host.
- Limits: 1,024 tokens per question + chunk, 100 chunks per request, 500 requests a month and 60 a minute on Starter. Above that, requests are blocked, not billed. Standard costs $2 per 1,000 requests.
- Sources, read 2026-12-25: docs.pinecone.io (rerank guide, rate limits), pinecone.io/pricing, and `get_model` of the installed SDK 11.1.0.

**If the reranker is unavailable** (limit reached, service down, timeout of 10 s with one retry), search returns the hybrid order and sets `rerank_error`. A wrong key or model name still raises an error.

## Result on the dev cases (real run, 2026-12-25)

24 dev cases, 500-token chunks, BM25 weight 0.5 (`scripts/eval_rerank.py`, `evals/results/rerank_dev.csv`). A second run gave identical rankings.

| Search | Recall@5 | MRR@10 |
|---|---|---|
| dense | 1.000 | 0.938 |
| hybrid | 0.979 | 0.917 |
| hybrid + rerank | 1.000 | 0.875 |

- **Better:** DEV-12 (both relevant chunks are in the top 5 again) and DEV-16 (Russian question: right chunk moved from 2nd to 1st).
- **Worse:** DEV-03, DEV-09 (right chunk 1st → 2nd) and DEV-21 (1st → 3rd). In DEV-03 the outdated policy v1 moved above v2.
- **Not solved:** the outdated document is still first in DEV-11 and DEV-15. The reranker judges the topic, not whether a document is current.
- **Time:** the rerank request took 0.78 s (median) one at a time.

## Decision: the app uses rerank, against our own rule

The rule fixed before the run was: use rerank only if neither metric falls. MRR@10 fell, so **the rule says no**. We use it anyway because the assignment requires reranking to run. All 5 chunks go to the LLM, so Recall@5 matters more here than the exact place, but dense search alone also reached 1.000. **On dev, rerank has not shown a clear benefit.**

## Not done yet

- Filtering out superseded and obsolete documents, and removing duplicates (next part of Step 7).
- Re-checking the BM25 weight and chunk size after Step 7.
- Dense vs hybrid vs hybrid + rerank on the 40 held-out cases, with answer quality (Step 20).
