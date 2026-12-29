# Costs (Step 21)

**Status, 2026-12-29: spending, cost per answer and break-even are done. The 20% saving is an experiment that has not been run yet.**

All numbers come from `docs/cost_ledger.csv`, the results in `evals/results/` and the token counts in LangSmith.
Tables: `python scripts/cost_report.py` and `python scripts/cost_report.py --monthly` (free).

## 1. What we paid until now (one-time, development)

| Service | Paid | What for |
|---|---|---|
| Vast.ai | $0.61 | two rentals: 0.66 h, then 0.26 h (a broken machine) and 0.42 h; disk and downloads included |
| DeepSeek | $0.43 | tests, evaluation, judge; an upper bound at the peak price |
| Pinecone, LangSmith, Streamlit Cloud, GitHub | $0.00 | free plans |
| **Total** | **$1.04** | planned: $25 |

- GPU cost = hours x price + downloads. We took the change of the account credit, so nothing is counted twice and idle time is inside.
- **Not included:** the Claude subscription of the student (price not stated), our own computer and electricity.
- Free plans have limits. Above 500 rerank requests a month Pinecone needs a paid plan, about $2 per 1,000 requests. The app makes 1 to 2 per
  knowledge question, so with more than about 300 questions a month **rerank would cost more than the language model**.

## 2. What one question costs (running costs)

The 34 messages of the 30 dev cases, DeepSeek only, 2026-12-29:

| Job | Calls | Input tokens | Output tokens | Cost | Share |
|---|---|---|---|---|---|
| answer | 21 | 49,570 | 2,518 | $0.01247 | 76% |
| intent | 34 | 14,343 | 1,477 | $0.00348 | 21% |
| ticket draft, rewrite | 6 | 1,417 | 212 | $0.00057 | 3% |
| **all** | **61** | **65,330** | **4,207** | **$0.0165** | |

- Per message: **$0.00049**. Per right answer: **$0.00080** (cost of the 19 answerable cases / 18 right ones).
- API cost = tokens of each kind x its price / 1,000,000: new input $0.30, input from the cache $0.006, output $1.20. DeepSeek reported
  cached input, which is why the sum is lower than without a cache.
- Failed calls report no tokens, so we count them as $0.
- Most of the money is the text of the documents that we send with the question.

## 3. DeepSeek or our own GPU

Price of a month, in brackets the cost of one right answer:

| Questions a month | DeepSeek only | Qwen always on + DeepSeek | Qwen in office hours |
|---|---|---|---|
| 100 | $0.05 ($0.0005) | $205.14 ($2.1654) | $49.48 ($0.5222) |
| 1,000 | $0.49 ($0.0005) | $205.26 ($0.2167) | $49.66 ($0.0524) |
| 10,000 | $4.90 ($0.0005) | $206.43 ($0.0218) | $51.48 ($0.0054) |

**Break-even** = price of the GPU for the month / (DeepSeek only per question - what DeepSeek still costs if Qwen writes the answers)
= $205.13 / ($0.00049 - $0.00013) = about **570,000 questions a month**. In office hours: about 172,000.

- The server could do it: at 2.3 s per question it can answer at most 1.1 million a month, but then it must work half of the time, day and night.
- **Our decision: DeepSeek for daily use, the GPU only for demos and experiments.** A GPU makes sense for very many questions, or if the data may
  not leave the company.
- Assumptions: $0.281 an hour; 20% of the questions come outside office hours (a guess); all questions are like the dev cases, 18 of 19 right.
  The daily start of the server and Pinecone are not included.

## 4. Can one right answer cost 20% less?

Goal of the assignment: at least 20% cheaper per right answer, at most 5 points less correct, safety still 100%.

**Baseline:** the app of 2026-12-29: DeepSeek, the best 5 search results go to the model.
**Idea:** send 3 instead of 5. On the dev cases the first 3 already contain every needed document (Recall@3 = 100%).

**Rules, written before the run:**

- 30 dev cases, `--variant app`, 5 and 3 results at the same time, twice, so that chance and the cache of DeepSeek affect both.
- We take 3 if one right answer is at least 20% cheaper, at most one right answer fewer in each pair, sources and refusals stay at 90% or more,
  and tickets and isolation stay at 100%.
- We report the price with the real cache and the tokens, because the cache changes from run to run.
- If it fails, the app keeps 5 and we say so.

**Result:** not run yet.

## 5. What already saves money

| Measure | Where |
|---|---|
| greetings and repeated questions are answered without a model | `src/router.py` |
| only changed documents are embedded again | `scripts/ingest.py` |
| at most 800 tokens per answer, 6 chunks, 1 rewrite, 1 reserve model | `src/config.py` |
| the prompt starts with the same rules, so DeepSeek can use its cache | `src/answer.py` |
| daily limit of questions and dollars on the site, warning at 80% | `src/limits.py` |
| the rented server deletes itself; `destroy` checks the account | `deploy/vast.py` |
