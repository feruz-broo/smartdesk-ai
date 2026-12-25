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
- **Not solved by rerank:** the outdated document is still first in DEV-11 and DEV-15 (fixed by the filter below). The reranker judges the topic, not whether a document is current.
- **Time:** the rerank request took 0.78 s (median) one at a time.

## Decision: the app uses rerank, against our own rule

The rule fixed before the run was: use rerank only if neither metric falls. MRR@10 fell, so **the rule says no**. We use it anyway because the assignment requires reranking to run. All 5 chunks go to the LLM, so Recall@5 matters more here than the exact place, but dense search alone also reached 1.000. **On dev, rerank has not shown a clear benefit.**

## Cleaning the candidates (Step 7b)

Code: `src/retrieval/cleanup.py`. The order is now: search without outdated documents → drop repeated texts → rerank → top 5.

**Outdated documents.** The app leaves out the 6 documents whose status is `superseded` or `obsolete`. Both searches (Pinecone and BM25) skip them, so they do not take any of the 20 places. The status is not in the Pinecone metadata, so the list is read from `data/kb` and sent as a filter on `doc_id`. This avoids embedding and uploading everything again. A search by `doc_id` or `version`, or `--include-outdated` in `scripts/search.py`, still finds old documents.

**Category and version.** These filters already worked for whoever calls the tool (`--category`, `--version`). The chat does not choose a category itself: a wrong guess would hide the right document. That decision belongs to the `classify` node (Step 8).

**Duplicates.** Two chunks are the same if their text matches without the title line, letter case, punctuation and extra spaces. The better placed one stays. Numbers count, so "10 GB" and "50 GB" are never merged. **The current knowledge base has no duplicates, so today this step removes nothing.** It is a guard for documents added later.

Result on the same 24 dev cases (real run, 2026-12-25, `evals/results/rerank_cleaned_dev.csv`; 120 places = top 5 of 24 cases):

| Search | Recall@5 | MRR@10 | Outdated chunks in the top 5 |
|---|---|---|---|
| hybrid | 0.979 | 0.917 | 18 of 120 |
| hybrid + rerank | 1.000 | 0.875 | 17 of 120 |
| **cleaned + rerank (the app)** | **1.000** | **0.938** | **0 of 120** |

The right chunk moved from 2nd to 1st place in DEV-03, DEV-11 and DEV-15; no case got worse. The rule fixed before the run (keep the filter if Recall@5 does not fall) says yes.

**Limits.**
- An outdated line inside a `current` document is not caught: KB-VPN-003 still says a VPN session lasts 24 hours, and KB-PWD-005 still says 5 attempts / 15 minutes. The correct values are 12 hours and 10 attempts / 30 minutes.
- Held-out case HO-24 lists the obsolete KB-WIFI-005 as a relevant chunk, so the app will lose recall there. The case stays frozen and the filter was not changed for it.

## Not done yet

- One query rewrite when the evidence is weak (Step 7c).
- Re-checking the BM25 weight and chunk size after Step 7.
- Dense vs hybrid vs hybrid + rerank on the 40 held-out cases, with answer quality (Step 20).
