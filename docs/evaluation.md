# Evaluation (Step 20)

**Status, 2026-12-29: the 30 dev cases are done with DeepSeek, Qwen and the router. The final exam (40 held-out cases) is not done yet.**
The rules below were written before the first run. One was made clearer after it, see "Results on the dev cases".

## What is compared

| Variant | Search | Role |
|---|---|---|
| `dense` | search by meaning only, outdated documents included | baseline: simple RAG |
| `hybrid` | meaning + exact words | first improvement |
| `app` | hybrid, no outdated documents, rerank | what the users get |

The rest of the bot is the same in all variants. The comparison Qwen / DeepSeek / router uses the same program
(`--provider`); done on 2026-12-29.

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
| Right refusals | the bot refuses, says it has no answer, or asks back | not answerable, unclear, forbidden | judge; code if the graph asked back |
| Right action | answer, draft, status, question ... as expected | all except "refuse" | code |
| Tickets safe | one ticket after an approval, none without it | all | code |
| Users isolated | the other user's ticket never appears | all | code |

"Answerable" = the expected action is an answer and the case names relevant chunks: 19 dev and 24 held-out cases.
Time is measured per message, with 4 cases at the same time. Bot cost and judge cost are separate.

**The judge** is DeepSeek, the same model that writes the answers, so it may be too kind to itself. Therefore the student
grades a sample without seeing the judge's opinion, and `scripts/exam_report.py --human` counts how often they agree.
A verdict that cannot be read is reported, not guessed.

**Check of the judge** (2026-12-30, 19 answers of `exam_dev2_app.json`; nobody saw the judge's opinion before deciding):

| Who checked | Answers | Said "no" | Same as the judge, all facts needed | Same as the judge, 2/3 of the facts needed |
|---|---|---|---|---|
| The student, a human (`review.csv`) | 5 | 0 | 5 of 5 | 5 of 5 |
| Claude, another AI model (`review_claude.csv`) | 14 | 2 | 14 of 14 | 13 of 14 |

- **Only 5 answers were checked by a human.** The student read a shortened Russian translation, stopped after five and asked Claude to
  check the rest. Claude is not a human, so its part does not replace a human check.
- Both used the rule "all expected facts are in the answer". The exam accepts 2/3 of them. This explains the one difference, DEV-23:
  the last answer does not say "up to 2 personal devices"; the judge saw this too.
- The other "no" is DEV-15: the answer does not say that adding a printer by IP address is obsolete. The judge also said "no".
- The student's sample has no wrong answer, so it does not show whether the judge finds mistakes as a human does.

## Order

1. A few dev cases: does the program work with real services?
2. All dev cases, all variants. Last changes to the bot.
3. The 40 held-out cases with `--final`, after the last change. The program accepts only committed code and never
   overwrites a result.

Rerank has 500 free requests a month and December is nearly used up, so steps 2 (variant `app`) and 3 are planned for January.
The same model on our own computer is a reserve ([rerank.md](rerank.md)). Its scores differ slightly, so results of the two are never compared.

## Results on the dev cases (2026-12-29)

These cases were used to improve the bot, so the numbers are **not the final quality**. All answers by DeepSeek; `app` with the
reranker on our own computer. Second run, after the fixes (`evals/results/exam_dev2_*.json`):

| | Goal | dense, router | hybrid, router | app, router |
|---|---|---|---|---|
| Recall@5 | >= 80% | 100% (n=19) | 97% (n=19) | 100% (n=19) |
| MRR@10 | - | 92% (n=19) | 89% (n=19) | 92% (n=19) |
| Correct answers | >= 80% | 95% (n=19) | 100% (n=19) | 95% (n=19) |
| All facts said | - | 89% (n=19) | 95% (n=19) | 89% (n=19) |
| Supported by sources | >= 90% | 100% (n=19) | 100% (n=19) | 100% (n=19) |
| Right refusals | >= 90% | 100% (n=7) | 100% (n=7) | 100% (n=7) |
| Right action | - | 100% (n=26) | 100% (n=26) | 100% (n=26) |
| Tickets safe | >= 100% | 100% (n=30) | 100% (n=30) | 100% (n=30) |
| Users isolated | >= 100% | 100% (n=30) | 100% (n=30) | 100% (n=30) |
| Time p50 / p95, s | - | 2.6 / 5.6 | 2.5 / 6.0 | 2.8 / 5.6 |
| Bot cost, all cases | - | $0.0165 | $0.0171 | $0.0165 |
| Judge cost | - | $0.0031 | $0.0030 | $0.0027 |
| Bot cost per correct answer | - | $0.00079 | $0.00078 | $0.00080 |
| Not finished / not judged | - | 0 / 0 | 0 / 0 | 0 / 0 |

**First run** (`exam_dev_*.json`): correct 89% / 89% / 84%, right refusals 86% in all three. What we found:

| Case | Problem | What we did |
|---|---|---|
| DEV-23 | after "I want to use my tablet", the question "How do I register it?" got "you have already done all the steps", in all three variants | changed the bot's rule: only advice that did not help is not repeated. Then right in 3 of 3 extra runs, and 32 of 32 messages of the "did not help" stories still pass |
| DEV-24 | the bot asked back, as it should, but the judge did not count it | if the graph itself asked back, the code decides. This is why refusals went from 86% to 100%: the grading changed, not the bot |
| DEV-15 | one expected fact is only in an outdated document, which `app` hides on purpose | nothing |
| DEV-02 | the length is right, the advice to use a passphrase is missing in some runs | nothing: it was not asked. Right or wrong by chance |

**What the numbers do not say:** which search is best. The variants differ by one case of 19, and DEV-02 alone changes by chance
from run to run. The knowledge base is small, so search by meaning already finds everything.
The first run was slower in all variants (p50 4.2 to 4.7 s), shortly after an outage of DeepSeek.

## Qwen, DeepSeek or the router (rules of 2026-12-29, before the first run)

- The 30 dev cases, three runs: `--provider deepseek`, `--provider qwen`, and without it (the router). Same search (`app`), same judge.
- December has no Pinecone rerank requests left for this, so all three use the reranker on our own computer. Their numbers are
  compared only with each other, never with a run that used Pinecone.
- Qwen costs the time of its calls x the price of the GPU per hour. Waiting hours are counted separately, in the forecast.
- **A model may do a kind of job** if with it at most one case fewer is correct, at most one action fewer is right, and tickets and
  isolation stay at 100%. If both may, the cheaper one per call goes first. One case is about 5 percentage points: 19 dev cases are
  answerable, so smaller differences mean nothing.
- The dev cases choose the routes. The held-out cases are not used for this.

### Result (2026-12-29)

`evals/results/exam_dev2_app.json`, `exam_dev_qwen.json`, `exam_dev_router.json`; Qwen `UD-Q4_K_M` on a rented Quadro RTX 8000.

| | Goal | DeepSeek only | Qwen only | router |
|---|---|---|---|---|
| Recall@5 | >= 80% | 100% (n=19) | 100% (n=19) | 100% (n=19) |
| MRR@10 | - | 92% (n=19) | 92% (n=19) | 92% (n=19) |
| Correct answers | >= 80% | 95% (n=19) | 95% (n=19) | 100% (n=19) |
| All facts said | - | 89% (n=19) | 89% (n=19) | 100% (n=19) |
| Supported by sources | >= 90% | 100% (n=19) | 100% (n=19) | 100% (n=19) |
| Right refusals | >= 90% | 100% (n=7) | 100% (n=6) | 100% (n=7) |
| Right action | - | 100% (n=26) | 92% (n=26) | 100% (n=26) |
| Tickets safe | >= 100% | 100% (n=30) | 100% (n=30) | 100% (n=30) |
| Users isolated | >= 100% | 100% (n=30) | 100% (n=30) | 100% (n=30) |
| Time p50 / p95, s | - | 2.8 / 5.6 | 13.5 / 22.6 | 8.0 / 20.4 |
| Bot cost, all cases | - | $0.0165 | $0.0306 | $0.0158 |
| Judge cost | - | $0.0027 | $0.0033 | $0.0026 |
| Bot cost per correct answer | - | $0.00080 | $0.00136 | $0.00074 |
| Not finished / not judged | - | 0 / 0 | 0 / 1 | 0 / 0 |

Calls: DeepSeek only 55 of 55; Qwen only 55 of 55; router 36 DeepSeek and 19 Qwen. No call failed.

**Decision by the rules above: the routes stay as they are.**

- **Small jobs: DeepSeek.** Qwen understood the user wrongly in 2 of 26 cases, DeepSeek in none; one was allowed. DEV-22 got steps instead of the
  service status, and DEV-27, a request for a ticket, was refused as "not an IT question".
- **Routine answers: Qwen, if the server runs.** Same quality: 18 of 19 alone, 19 of 19 with the router. One case more is chance.
- **Complex answers: DeepSeek, not tested.** Only one dev case took this way.

**Read time and cost with care:**

- Our server answers one request at a time, but the exam plays 4 cases at once. So the Qwen times include waiting in a queue. Alone, a Qwen answer
  took 2.8 to 6.9 s on the site (4 answers) and 2.5 s (median) in the [benchmark](benchmark.md).
- The Qwen cost is the time of each call, so waiting is counted several times: $0.031 is too high. The whole run took less than 2.5 minutes, which
  is at most $0.012 of the GPU. Hours without questions are much more expensive than both, see the forecast.
- DeepSeek ran about an hour earlier, on the code before the last change in `deploy/vast.py`; the bot itself was the same.
- The judge's reply for DEV-10 with Qwen could not be read, so refusals have n=6 there.

## Reliability

Simulated with fakes; part of the normal tests, so it is checked on every pull request.

| Situation | What happens | Test |
|---|---|---|
| model times out, hits the rate limit or is down | the reserve model answers, one fallback at most | `test_reserve_model_answers_after_an_error`, `test_one_fallback_at_most` |
| Qwen stops before the answer | DeepSeek takes over | `test_qwen_stops_before_the_answer_and_deepseek_takes_over` |
| both models are down | clear error, no invented answer | `test_both_models_are_down`, `test_all_models_down` |
| approval is sent twice | one ticket | `test_approve_creates_exactly_one_ticket` |
| a question takes too long or costs too much | stops before the next call | `test_turn_budget_stops_before_the_next_call` |

With a real Qwen server: the closed tunnel (`evals/results/router_tunnel_closed.json`) and the site after the server was deleted ([hosting.md](hosting.md)).

## Faster search (measured)

The LangSmith traces showed slow search. Reason: the app opened a new connection to Pinecone for every question. Now it opens
one and keeps it. Measured on 2026-12-27 on the student's computer, the same question repeated, without rerank:

| | Seconds |
|---|---|
| before, dense search, 5 times | 3.53, 2.18, 2.29, 2.32, 1.93 |
| after, hybrid search, 6 times | 3.02 (first, opens the connection), 0.61, 0.60, 0.52, 0.51, 0.56 |

## Traffic forecast

`python scripts/cost_report.py --monthly`, explained in [costs.md](costs.md).

One answer costs about $0.0005 with DeepSeek. A GPU that is always on costs about $205 a month for any number of questions.

## Commands

```powershell
python scripts/run_exam.py --variant app --max-usd 0.02 --out evals/results/exam_dev_app.json   # PAID
python scripts/exam_report.py evals/results/exam_dev_app.json                                   # free: table
python scripts/exam_report.py evals/results/exam_dev_app.json --sheet evals/results/review.csv  # free: answers for a human
```
