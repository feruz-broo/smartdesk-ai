# Chunk size 300 vs 500: retrieval quality (Step 2b)

Statistics of both sizes (number of chunks, tokens per chunk) are in `docs/chunking_comparison.md`. This page measures which size finds the answers better.

## How it was measured

- Data: 500-token chunks in Pinecone namespace `dev` (33 chunks), 300-token chunks in namespace `test` (47 chunks). The 300 upload was approved by the student on 2026-12-25; it embedded 9,256 tokens, free on the Starter plan.
- Cases: only the 10 dev cases that existed then (`evals/dev_cases.yaml`); 8 of them have relevant chunks. Held-out cases were not used.
- Chunk IDs differ between sizes, so a result counts if its chunk comes from a **document** that holds the answer.
- Metrics on the chunk list as the LLM gets it:
  - Recall@5: share of relevant documents among the first 5 chunks
  - MRR@10: 1 / place of the first chunk from a relevant document
  - tokens@5: tokens in the first 5 chunks, i.e. what one answer sends to the LLM
- Hybrid search uses the weights tuned in Step 6c (dense 1.0 / BM25 0.5). They were tuned on 500-token chunks.
- Choice rule, fixed before the run: higher Recall@5, then higher MRR@10; on a tie keep 500 (the size already in use).

## Result (real run, 2026-12-25, `evals/results/chunk_sizes_dev.csv`)

| Size | Chunks | Search | Recall@5 | MRR@10 | tokens@5 |
|---|---|---|---|---|---|
| 500 | 33 | dense | 1.000 | 1.000 | 1476 |
| 500 | 33 | hybrid | 1.000 | 1.000 | 1476 |
| 300 | 47 | dense | 1.000 | 1.000 | 998 |
| 300 | 47 | hybrid | 1.000 | 1.000 | 1003 |

## Decision: keep 500

- **Quality: a tie.** Both sizes put a chunk from the right document first in all 8 cases. By the rule, 500 stays.
- **Cost: 300 is smaller.** Five 300-token chunks are about 32% fewer input tokens (≈1,000 instead of ≈1,480). With DeepSeek at $0.30 per 1M input tokens that saves about $0.00014 per answer: real, but very small at our volume.
- **Risk of 300:** an answer that needs a whole document section may be split over two chunks, so the LLM can see only half of it. The dev metrics check only whether the right document is found, not whether the chunk holds the full answer.

## Limits

- 8 cases is very few, and both sizes scored the maximum, so the dev set cannot separate them.
- Answer correctness with each size was **not measured**: that needs LLM calls on the held-out set (Step 20).
- If Step 20 shows the same quality, 300 can be reconsidered for its lower token cost.

The 300-token chunks stay in namespace `test` as an experiment. The app uses only `dev`.

## Re-check on 30 dev cases (2026-12-25)

The same script and rule on 30 dev cases, 24 of them with relevant chunks (`evals/results/chunk_sizes_dev30.csv`):

| Size | Search | Recall@5 | MRR@10 | tokens@5 |
|---|---|---|---|---|
| 500 | dense | 1.000 | 0.938 | 1463 |
| 500 | hybrid | 0.979 | 0.917 | 1468 |
| 300 | dense | 1.000 | 0.910 | 1001 |
| 300 | hybrid | 1.000 | 0.938 | 1019 |

- By the rule (hybrid search), **300 now wins**, by a small margin. With dense search only, 500 has the higher MRR@10.
- This used BM25 weight 0.5. The sizes were **not compared** at weight 0.25, which did better at 500 (`docs/hybrid_search.md`), so the lead of 300 may come from the weight.

**Decision: keep 500 for now, although the rule picks 300.** Size and weight should be re-checked together after Step 7; that is **not done yet**.
