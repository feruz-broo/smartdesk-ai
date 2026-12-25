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

## Weights: not tuned yet (Step 6c)

Both weights are 1.0. Following the plan, they may be tuned **only on the 10 dev cases**, after the 40 held-out cases are frozen.
