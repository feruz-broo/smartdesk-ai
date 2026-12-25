# Hybrid search: choice and reasons (Step 6b)

## The two options from the plan

| | A. One hybrid Pinecone index | B. Two searches + RRF (**chosen**) |
|---|---|---|
| How it works | Each record stores a dense and a sparse vector; one query returns one list | Dense search (Pinecone) and sparse search (BM25) each return a list; the lists are merged by rank |
| Index metric | Must be `dotproduct`: "the only combination that supports dense/sparse search on a single index" (Pinecone docs) | Our existing `cosine` index stays as it is |
| What we would need to do | Create a new index, re-embed and re-upload all chunks with a sparse model (`pinecone-sparse-english-v0`) | Nothing in Pinecone; BM25 runs locally from `data/kb` |
| Weights | Set by scaling the query vectors on our side (`alpha`); Pinecone has no built-in weight parameter | One weight per list in the RRF formula (`src/config.py`) |
| Score scales | One combined score | Not a problem: RRF uses places, not scores |
| Status in Pinecone docs | Described on a page in the legacy Vectors API section | Pinecone's RRF guide says client-side fusion is needed for "rankings from two different indexes" |

Sources, read 2026-12-25:
- https://docs.pinecone.io/guides/search/hybrid-search
- https://docs.pinecone.io/guides/legacy/vectors-api/hybrid-search-single-index.md
- https://docs.pinecone.io/guides/search/reciprocal-rank-fusion.md

## Why B

1. **No new index and no re-upload.** Option A needs a `dotproduct` index, but ours is `cosine`. Moving would mean creating a second index and loading all chunks again, and the old index would have to be deleted at some point.
2. **Free.** BM25 runs locally on 33 chunks in milliseconds. Option A would add sparse embedding calls for every upload and every question.
3. **Different score scales do not matter.** Dense scores on our data are about 0.1–0.5, BM25 scores about 1–15. Adding them directly would let BM25 win every time. RRF ignores the scores and uses only the places in each list.
4. **Easy to explain and test.** The formula is one line, and each search can be tested on its own (`scripts/search.py --mode dense|sparse|hybrid`).
5. **Each search stays visible.** When an answer is wrong, we can see which of the two searches missed the chunk.

The cost of B: two calls per question instead of one (a local BM25 call and a Pinecone call). Also, the BM25 index is built from `data/kb`, so after editing documents you must run `scripts/ingest.py --upload`, or Pinecone and BM25 will hold different chunks.

## How RRF works

```
score(chunk) = HYBRID_DENSE_WEIGHT  / (RRF_K + place in dense list)
             + HYBRID_SPARSE_WEIGHT / (RRF_K + place in BM25 list)
```

- Place 1 is the best. A chunk missing from a list gets nothing from that list.
- A chunk found by both searches gets two parts, so it usually wins.
- `RRF_K = 60` is the value from the original RRF paper and from Pinecone's RRF guide. It keeps the gap between place 1 and place 2 small, so one list alone cannot decide the result.
- Each search returns `HYBRID_CANDIDATES = 20` chunks before the merge. After the merge we keep `top_k` (5 for answers).

Code: `src/retrieval/fusion.py`, `search_knowledge_base_hybrid` in `src/tools/search_knowledge_base.py`. The answer (`src/answer.py`) and the chat now use hybrid search.

## First real runs (top 3, namespace `dev`, 2026-12-25)

| Question | Place 1 | Correct? |
|---|---|---|
| `SW-403` | KB-SW-004 Software installation error codes | yes |
| `VPN-403 access denied` | KB-VPN-002 VPN error codes | yes |
| `I can't get into my mailbox` | KB-EMAIL-003 Email error codes | plausible |
| `printer paper jam` | KB-PRN-002 Printer error codes | yes |
| `error 1603` | KB-SW-004 Software installation error codes | yes |

These are spot checks, not a measurement. Recall@5 and MRR for dense, sparse and hybrid are **not done yet**. They need the frozen eval cases (Step 19).

## Weights: tuned on the dev cases (Step 6c)

The order of work, visible in Git:
1. The 50 evaluation cases were written and frozen first (commit "freeze 50 evaluation cases").
2. Only after that, `scripts/tune_hybrid.py` ran. It reads only `evals/dev_cases.yaml`.

8 of the 10 dev cases have relevant chunks (the other two are a vague question and a refusal). Each case got one dense search and one BM25 search with 20 candidates. Then each weight pair was merged with RRF. Real run, 2026-12-25 (`evals/results/hybrid_weights_dev.csv`):

| Dense | Sparse | Recall@5 | MRR@10 |
|---|---|---|---|
| 1.0 | 0.0 (dense only) | 1.000 | 1.000 |
| 0.0 (BM25 only) | 1.0 | 1.000 | 0.771 |
| 1.0 | 0.25 | 1.000 | 1.000 |
| **1.0** | **0.5 (chosen)** | **1.000** | **1.000** |
| 1.0 | 0.75 | 1.000 | 0.938 |
| 1.0 | 1.0 (start) | 1.000 | 0.875 |
| 0.75 | 1.0 | 1.000 | 0.812 |
| 0.5 | 1.0 | 1.000 | 0.812 |
| 0.25 | 1.0 | 1.000 | 0.812 |

**What we see.** Every setting finds all relevant chunks in the top 5. The differences are only in the order:
- With 1.0 / 1.0, two cases put the right chunk 2nd instead of 1st: DEV-01 "connect to the VPN from my Windows laptop at home" and DEV-03 "my mailbox is getting full". BM25 followed common words ("VPN", "laptop", "mailbox") and raised a neighbouring document (the VPN FAQ, the email error codes).
- On the error-code cases, dense search was already right, so BM25 added nothing on dev.

**Choice rule.** Highest Recall@5, then highest MRR@10; on a tie, keep the start 1.0 / 1.0. Three pairs tied (dense only, 1.0 / 0.25, 1.0 / 0.5), and the start was not one of them. The rule did not cover this case, so **after seeing the results** we added a tie-break: take the tied pair closest to the start, i.e. change as little as possible. That gives **1.0 / 0.5**. The choice is among pairs with equal dev scores and uses no held-out data.

**Why not dense only, although it scored the same.** The dev set has no case where dense search fails, so it cannot show what BM25 is for. With 0.5, BM25 stays as a smaller second vote for exact codes. The trade-off (tested in `tests/test_hybrid.py`): if dense puts a wrong code 1st and the right one 2nd, BM25 at 0.5 no longer moves the right one to 1st. It stays 2nd, still inside the 5 chunks the LLM sees.

**Limits.** 8 cases is very few, and every pair reached Recall@5 = 1.0. This is weak evidence. The real comparison (dense vs hybrid vs hybrid + rerank on the 40 held-out cases) is Step 20 and is **not done yet**.

## Re-check on 30 dev cases (2026-12-25)

20 dev cases (DEV-11 ... DEV-30) were added after the weights above were chosen, because 10 cases could not separate the settings. 24 of the 30 have relevant chunks. Real run with the same script and rule (`evals/results/hybrid_weights_dev30.csv`):

| Dense | Sparse | Recall@5 | MRR@10 |
|---|---|---|---|
| 1.0 | 0.0 (dense only) | 1.000 | 0.938 |
| 0.0 (BM25 only) | 1.0 | 0.938 | 0.646 |
| 1.0 | 0.25 (picked by the rule) | 1.000 | 0.938 |
| **1.0** | **0.5 (in use)** | **0.979** | **0.917** |
| 1.0 | 0.75 | 0.979 | 0.896 |
| 1.0 | 1.0 | 0.979 | 0.854 |
| 0.75 | 1.0 | 0.979 | 0.812 |
| 0.5 | 1.0 | 0.979 | 0.799 |
| 0.25 | 1.0 | 0.979 | 0.736 |

- **0.5 is no longer the best pair.** It loses to 0.25 on two cases. DEV-12 (contractor VPN access): the second relevant chunk, KB-VPN-001, leaves the top 5. DEV-19 (`MAIL-AUTH-01`): the right chunk is 2nd instead of 1st.
- **BM25 has not shown a benefit on dev.** 1.0 / 0.25 scores the same as dense only.
- **Outdated documents still come first** in DEV-11 (password policy v1) and DEV-15 (printer by IP, 2021), with both 0.25 and 0.5. A version filter (Step 7) should address this.

**Decision: keep 1.0 / 0.5 for now, although the rule picks 0.25.** The gap is two cases, and Step 7 (rerank, version filter) will change the order again. The weights must be re-checked after Step 7; that is **not done yet**.
