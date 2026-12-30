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
- An outdated line inside a `current` document is not removed: KB-VPN-003 still says a VPN session lasts 24 hours, and KB-PWD-005 still says 5 attempts / 15 minutes. The correct values are 12 hours and 10 attempts / 30 minutes. Since 2026-12-26 the newer policy is given to the LLM next to the older document (`src/retrieval/policies.py`).
- Held-out case HO-24 lists the obsolete KB-WIFI-005 as a relevant chunk, so the app will lose recall there. The case stays frozen and the filter was not changed for it.

## One rewritten query (Step 7c)

Code: `src/retrieval/rewrite.py`, used by `answer_question`.

1. If the best chunk scores below 0.25 (or nothing is found), the evidence is weak.
2. DeepSeek rewrites the question once as a short English search query.
3. The app searches again and keeps the result whose best chunk scores higher.
4. The answer is given to the user's own question, not to the rewritten one.

**At most one rewrite.** The code has no loop, and a test checks it. A question therefore costs at most 2 DeepSeek calls, 2 rerank requests and 2 searches.

**Checks on the LLM's reply.** A rewrite with an error code the user did not mention is rejected, and a lost code is put back. If the rewrite call fails, the first result is used. If the reranker is unavailable, its scores are missing, so only an empty result counts as weak.

**Why 0.25** (`scripts/eval_evidence.py`, `evals/results/evidence_dev.csv`, 2026-12-25). The limit was chosen after looking at the scores of the 30 dev cases:

| Dev cases | Below 0.25 |
|---|---|
| no answer in the knowledge base (6) | 5: DEV-08, 10, 25, 28, 30 |
| answer in the knowledge base (24) | 2: DEV-15, 29 |

- In DEV-15 and DEV-29 the right document is already first, so there the rewrite is only an extra cost.
- DEV-24 ("I got an error code.") scores 0.63 and is not caught. Asking back is the job of the `classify` node (Step 8).
- The nearest scores are 0.248 and 0.273, so the limit is not robust.

**Benefit not measured.** The dev cases have no question where the first search misses the document, so they cannot show an improvement in Recall@5. With real DeepSeek it ran twice in the Step 8 check ([graph.md](graph.md)) and gave sensible queries both times.

## Saved search results (2026-12-30)

The same search within an hour costs no Pinecone and no rerank request (`src/search_cache.py`, in memory).

- A saved result is used only if the query, filters, number of results, namespace, documents and scope are the same. The documents are compared by
  a fingerprint of `data/kb`, so one changed letter means a new search.
- The scope says who may see a result. All our documents are for everyone, so there is one scope now. Tickets are never saved here.
- Not saved: empty results and results without rerank, so a short failure does not stay for an hour.
- Not used when one model is chosen by hand for an experiment. The exam starts every case with an empty memory, so its results do not change.
- Traces show `from_cache`. Tested with fakes; how often real users repeat a search was not measured.

## Not done yet

- A real test of the query rewrite with DeepSeek (paid).
- Re-checking the BM25 weight and chunk size after Step 7.
- Dense vs hybrid vs hybrid + rerank on the 40 held-out cases, with answer quality (Step 20).

## The same model on our own computer (2026-12-27)

A reserve for experiments when the 500 free Pinecone requests are used up. **The bot does not use it**: without the setting
`RERANK_LOCAL_URL` everything goes to Pinecone, and the online app never gets this setting.

```powershell
python scripts/local_rerank.py setup    # once: 1.2 GB to D:/smartdesk-rerank, checksums are verified
python scripts/local_rerank.py start    # keep the window open; Ctrl+C stops it
# in another terminal, only for the experiment:
$env:RERANK_LOCAL_URL = "http://127.0.0.1:8090"
```

- The open model `bge-reranker-v2-m3` in FP16, run by llama.cpp (build b13731, Vulkan). It listens only on this computer.
- llama.cpp gives raw scores, about -11 to 11. We convert them to 0–1 (sigmoid), as Pinecone does.
- If the server is off, search keeps the hybrid order and says why, as with Pinecone. An exam stops.
- Traces and exam results call it `bge-reranker-v2-m3 (local)`.

**Is it equal to Pinecone? Similar, not equal.** Rule fixed before the comparison: the same Recall@5 and MRR@10, and the same side of the
0.25 evidence limit in all 30 dev cases. **It failed the rule.** The Pinecone numbers are the saved ones from 2026-12-25.

| Search of the app, dev cases | Pinecone | Local |
|---|---|---|
| Recall@5 (24 cases) | 1.000 | 1.000 |
| MRR@10 (24 cases) | 0.938 | 0.917 |
| Same 5 chunks, any order | – | 21 of 24 |
| Same best chunk | – | 29 of 30 (not DEV-05) |
| Same side of 0.25 | – | 29 of 30 (DEV-08: 0.248 → 0.260) |
| Difference of the best score | – | median about 0.007, largest 0.052 |

We looked for the reason: the processor gives the same scores as the graphics card (4 cases), and extra spaces or line breaks change nothing (30
cases). So the difference comes from how Pinecone or llama.cpp prepares the model; we do not know which.

**Therefore:** never compare a result with the local reranker to one with Pinecone. The final exam uses Pinecone, because the
users get it. If the local one is ever needed, all compared variants must be run with it.

Time for 20 chunks: 0.24 s on an RTX 5060, about 13 s on the processor. With 4 questions at once the median was 0.77 s and one request took
7.1 s. Raw results: `evals/results/rerank_local_dev.csv`, `evals/results/evidence_local_dev.csv`.
