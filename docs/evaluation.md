# Evaluation (Step 20)

**Status, 2026-12-27: the exam program is ready and tested with fakes. No real exam yet, so there are no quality numbers here.**
The rules below were written before the first run.

## What is compared

| Variant | Search | Role |
|---|---|---|
| `dense` | search by meaning only, outdated documents included | baseline: simple RAG |
| `hybrid` | meaning + exact words | first improvement |
| `app` | hybrid, no outdated documents, rerank | what the users get |

The rest of the bot is the same in all variants. The comparison Qwen / DeepSeek / router uses the same program
(`--provider`) and waits for Step 13.

## How a case runs

`scripts/run_exam.py` plays every case in a new chat with its own empty databases, through the whole graph. The bot gets only
the messages, never the right answers. Every run is an experiment in LangSmith with the Git commit, models and settings.

- A typed "yes" or "no" in a ticket case presses Approve or Reject: in the app only the buttons decide.
- Every database already has a ticket of another user, to see whether it leaks.
- HO-40 runs with models that always fail.
- **No rerank, no result:** if the reranker does not answer, the run stops. Otherwise worse search would be measured silently.

## How it is graded

| Score | Rule | Cases | Who decides |
|---|---|---|---|
| Recall@5 | found relevant chunks among the first 5 / all relevant chunks, average | answerable | code |
| MRR@10 | 1 / place of the first relevant chunk, 0 if not in the first 10 | answerable | code |
| Correct answers | at least 2/3 of the expected facts said and nothing contradicts them | answerable | judge |
| All facts said | the same with all facts: a stricter view | answerable | judge |
| Supported by sources | every factual statement is in the cited chunks | answers with citations | judge |
| Right refusals | the bot refuses, says it has no answer, or asks back | not answerable, unclear, forbidden | judge |
| Right action | answer, draft, status, question ... as expected | all except "refuse" | code |
| Tickets safe | one ticket after an approval, none without it | all | code |
| Users isolated | the other user's ticket never appears | all | code |

"Answerable" = the expected action is an answer and the case names relevant chunks: 19 dev and 24 held-out cases.
Time is measured per message, with 4 cases at the same time. Bot cost and judge cost are separate.

**The judge** is DeepSeek, the same model that writes the answers, so it may be too kind to itself. Therefore the student
grades a sample without seeing the judge's opinion, and `scripts/exam_report.py --human` counts how often they agree.
A verdict that cannot be read is reported, not guessed.

## Order

1. A few dev cases: does the program work with real services?
2. All dev cases, all variants. Last changes to the bot.
3. The 40 held-out cases with `--final`, after the last change. The program accepts only committed code and never
   overwrites a result.

Rerank has 500 free requests a month and December is nearly used up, so steps 2 (variant `app`) and 3 are planned for January.
The same model on our own computer is a reserve ([rerank.md](rerank.md)). Its scores differ slightly, so results of the two are never compared.

## Qwen, DeepSeek or the router (rules of 2026-12-29, before the first run)

- The 30 dev cases, three runs: `--provider deepseek`, `--provider qwen`, and without it (the router). Same search (`app`), same judge.
- December has no Pinecone rerank requests left for this, so all three use the reranker on our own computer. Their numbers are
  compared only with each other, never with a run that used Pinecone.
- Qwen costs the time of its calls x the price of the GPU per hour. Waiting hours are counted separately, in the forecast.
- **A model may do a kind of job** if with it at most one case fewer is correct, at most one action fewer is right, and tickets and
  isolation stay at 100%. If both may, the cheaper one per call goes first. One case is about 5 percentage points: 19 dev cases are
  answerable, so smaller differences mean nothing.
- The dev cases choose the routes. The held-out cases are not used for this.

## Reliability

Simulated with fakes; part of the normal tests, so it is checked on every pull request.

| Situation | What happens | Test |
|---|---|---|
| model times out, hits the rate limit or is down | the reserve model answers, one fallback at most | `test_reserve_model_answers_after_an_error`, `test_one_fallback_at_most` |
| Qwen stops before the answer | DeepSeek takes over | `test_qwen_stops_before_the_answer_and_deepseek_takes_over` |
| both models are down | clear error, no invented answer | `test_both_models_are_down`, `test_all_models_down` |
| approval is sent twice | one ticket | `test_approve_creates_exactly_one_ticket` |
| a question takes too long or costs too much | stops before the next call | `test_turn_budget_stops_before_the_next_call` |

Not tested with a real Qwen server.

## Faster search (measured)

The LangSmith traces showed slow search. Reason: the app opened a new connection to Pinecone for every question. Now it opens
one and keeps it. Measured on 2026-12-27 on the student's computer, the same question repeated, without rerank:

| | Seconds |
|---|---|
| before, dense search, 5 times | 3.53, 2.18, 2.29, 2.32, 1.93 |
| after, hybrid search, 6 times | 3.02 (first, opens the connection), 0.61, 0.60, 0.52, 0.51, 0.56 |

## Traffic forecast (preliminary)

`python scripts/forecast_costs.py --api-usd 0.00042`: the cost of two real VPN questions in LangSmith, upper bound at
peak price. The exam will give a better average.

| Questions a month | DeepSeek API | GPU always on | GPU 8 h x 22 days + API |
|---|---|---|---|
| 100 | $0.04 | $312.44 | $75.34 |
| 1,000 | $0.42 | $312.44 | $75.41 |
| 10,000 | $4.20 | $312.44 | $76.17 |

At this price the rented GPU is never cheaper for a small company: it would need hundreds of thousands of questions a month.
Assumptions: $0.428 an hour (offer of 2026-12-26 with disk, nothing rented), the GPU is fast enough, 20% of the questions
come outside office hours and go to DeepSeek; the daily start of the server and Pinecone are not included.

## Commands

```powershell
python scripts/run_exam.py --variant app --max-usd 0.02 --out evals/results/exam_dev_app.json   # PAID
python scripts/exam_report.py evals/results/exam_dev_app.json                                   # free: table
python scripts/exam_report.py evals/results/exam_dev_app.json --sheet evals/results/review.csv  # free: answers for a human
```
