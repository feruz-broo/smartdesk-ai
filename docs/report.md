# SmartDesk AI: technical report

**Draft of 2026-12-30.** Everything is measured except the final exam on the 40 held-out questions, which is planned for January 2027.
Places that wait for it are marked **not done yet**.

Repository: <https://github.com/feruz-broo/smartdesk-ai> ·
Demo: <https://smartdesk-ai-hfyaacpcue46qy4a2ynbwe.streamlit.app/> (the password is given privately)

## 1. Summary

SmartDesk AI is an IT helpdesk assistant for a fictional small company. It answers questions about VPN, Wi-Fi, email, printers, passwords
and software from 32 synthetic documents, cites its sources, says so when it has no answer, and creates a support ticket only after the user
presses Approve.

| Question | Answer |
|---|---|
| Does it answer correctly? | 18 of 19 answerable development questions (95%), all supported by their sources. Held-out questions: **not done yet** |
| Is it safe? | No ticket without approval, no duplicate and no ticket of another user in any of the 30 development cases, in every run |
| Which search is best? | Dense, hybrid and hybrid + rerank differ by one question of 19. Our knowledge base is too small to separate them |
| Which Qwen variant? | `UD-Q4_K_M`. Q5 answered no better and needs 3 GiB more GPU memory |
| Qwen or DeepSeek? | Equal on routine answers. Qwen misunderstood the user in 2 of 26 cases, so DeepSeek does the small jobs |
| What does it cost? | About $0.0005 per message with DeepSeek. The project has cost $1.65 of the planned $25 |
| When does our own GPU pay off? | Above about 570,000 questions a month |
| Was the goal "20% cheaper" reached? | **No.** Two attempts gave +1% and -7%. Section 8 explains why |

The most important limit: the system was improved on the same 30 development questions that produced most numbers in this report. They are
optimistic. Only the held-out questions can show the real quality.

## 2. Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit]
    S --> G[LangGraph]
    G --> P[(Pinecone: vectors, rerank<br/>local BM25)]
    G --> T[Tools: status, tickets]
    T --> A{Approve?}
    A -->|yes| D[(SQLite)]
    G --> R{Router}
    R --> Q[Qwen GGUF<br/>llama.cpp, rented GPU]
    R --> K[DeepSeek API]
    G -.-> L[LangSmith]
```

Each layer is separate: `app.py` only draws, `src/graph/` decides, `src/providers/` talks to the models, `src/retrieval/` searches, and
`src/tools/` holds the four tools. All model IDs, prices and limits are in `src/config.py`. More diagrams: [architecture.md](architecture.md).

### The graph

The graph has 15 nodes. It has a typed state, conditional edges and a SQLite checkpointer. The diagram in
[graph_diagram.md](graph_diagram.md) is exported from the code, and a test fails if they differ.

| Message | Path |
|---|---|
| greeting, repeated question, message with a password | fixed or saved reply, no model |
| IT question | classify → retrieve → assess → router → generate → validate |
| IT question with weak evidence | the same, with one rewritten search |
| "Is the VPN down?" | classify → service status |
| "Create a ticket" | classify → draft → **stop for approval** → create or reject |
| unclear / not about IT | a question back / a refusal |
| any error, timeout or limit | recover → finish |

**Limits per message:** 1 query rewrite, 1 change of the model after an error, 2 read calls, 1 write, 90 seconds and $0.01. The code counts
them, so the model cannot get around them.

### Design decisions

| Decision | Reason | Price of it |
|---|---|---|
| The model returns an intent as JSON, and the code chooses the next step; no native tool calling | the same path for both models, easy to test, the model cannot call a write tool | the paths are fixed in advance |
| Approval is `interrupt()` + saved state + a unique key in the database | the rule does not depend on what the model says | writing "yes" in the chat does nothing; the user must press the button |
| Rules instead of a model for routing | free, and every decision has a reason | the limits (300 characters, 2 errors, 60 seconds) are guesses |
| SQLite | enough for one small demo | the hosted demo can lose tickets after a restart; the page says so |

## 3. Retrieval

### Knowledge base

32 Markdown documents in six categories. They contain what makes real knowledge bases hard: overlapping FAQs, exact error codes such as
`VPN-403`, versioned policies, and 6 outdated documents that contradict the current ones.

The text is split by headings, then by length: 33 chunks of at most 500 tokens with 12% overlap. Every chunk has a fixed ID
(`KB-VPN-002#000`) and a hash of its content. `scripts/ingest.py` embeds only what changed and deletes what is gone.

### Search, step by step

1. **Dense search** in Pinecone (`llama-text-embed-v2`, 1024 dimensions, cosine): 20 candidates by meaning.
2. **BM25** on our side: 20 candidates by exact words. Codes are kept whole.
3. **Reciprocal rank fusion** merges the two lists by place, weights 1.0 and 0.5. Places are used because the scores have different scales
   (about 0.1–0.5 and 1–15).
4. **Outdated and repeated texts are removed.** Old documents can still be found by their ID or version.
5. **Rerank** (`bge-reranker-v2-m3`): the best 5 go to the model.
6. **Evidence check:** if the best score is below 0.25, the question is rewritten once and searched again.
7. **Citations are checked in code:** an ID that was not retrieved is removed, and an answer without a valid citation is not shown.

We chose fusion of two lists over one hybrid Pinecone index because the hybrid index needs another metric (dot product), so everything would
have to be uploaded again, and because each search can be tested alone.

### What we measured on the development questions

Search only, 24 questions with known chunks, Pinecone reranker, 2026-12-25 ([rerank.md](rerank.md)):

| Search | Recall@5 | MRR@10 | Outdated chunks in the top 5 |
|---|---|---|---|
| dense | 1.000 | 0.938 | not counted |
| hybrid | 0.979 | 0.917 | 18 of 120 |
| hybrid + rerank | 1.000 | 0.875 | 17 of 120 |
| **hybrid + rerank, without outdated documents (the app)** | **1.000** | **0.938** | **0 of 120** |

Recall@5 is the average share of the relevant chunks found in the first five. MRR@10 is 1 / place of the first relevant chunk.

- **The clear gain came from hiding outdated documents, not from a smarter model.** The right chunk moved from place 2 to 1 in three cases.
- **Hybrid and rerank did not beat dense search here.** With 33 chunks, search by meaning already finds everything.
- **We used rerank against our own rule.** The rule said "only if no metric falls", and MRR fell. We kept it because the assignment requires it.
- **Two settings are also not what our rules chose.** On 30 questions the rules preferred BM25 weight 0.25 and chunks of 300 tokens. The
  differences were one or two questions, and we did not repeat the check after adding rerank.

**When to skip reranking:** if the knowledge base is as small as ours, or if there are many questions. Above the 500 free requests a month,
rerank costs about $2 per 1,000 requests, and each question needs one or two. That is more than the language model costs. This is a
preliminary conclusion; the held-out comparison is **not done yet**.

## 4. Two models and the router

Both models have the same interface: `invoke(messages, options)`, `health()`, token usage and the same kinds of errors.

| | Qwen | DeepSeek |
|---|---|---|
| Model | `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q4_K_M`, revision `3260a77` | `deepseek-flash`, thinking off |
| Where | llama.cpp v1.2.0 on a rented GPU, only while needed | official API |
| Price | $0.281 per hour of the GPU | per 1M tokens: input $0.30, cached input $0.006, output $1.20 |
| Time limit | 5 s to connect, 30 s to answer, no repeat | 60 s, one repeat |

**Routing** happens before a call: routine answers go to Qwen, small jobs (intent, rewrite, ticket draft) and complex answers go to DeepSeek.
If no Qwen server is rented, DeepSeek does everything. **Fallback** happens after a failure: the other model gets the same job, at most once
per message. After two errors in a row a model is paused for 60 seconds. All rules: [router.md](router.md).

### Qwen only, DeepSeek only, router

The same 30 development cases and the same search, 2026-12-29:

| | DeepSeek only | Qwen only | Router |
|---|---|---|---|
| Correct answers (n=19) | 95% | 95% | 100% |
| Supported by sources (n=19) | 100% | 100% | 100% |
| Right action (n=26) | 100% | 92% | 100% |
| Tickets safe, users isolated (n=30) | 100% | 100% | 100% |
| Time p50 / p95 | 2.8 / 5.6 s | 13.5 / 22.6 s | 8.0 / 20.4 s |
| Model cost, all cases | $0.0165 | $0.0306 | $0.0158 |

- Qwen took a status question for a "how to" question and refused a ticket request as "not IT". That is why small jobs stay with DeepSeek.
- **Do not read the times and the Qwen cost as they are.** The exam plays four cases at once, but our server answers one request at a time, so
  the numbers include waiting. Alone, Qwen needed 2.5 s (median) in the benchmark and 2.8 to 6.9 s on the site.
- One question is about 5 percentage points. "100% against 95%" is not a proven difference.
- Only one development case was "complex", so sending complex questions to DeepSeek is still a guess.

### Reliability

| Failure | Result | How it was tested |
|---|---|---|
| timeout, rate limit, server down | the other model answers, one fallback at most | fakes, in every pull request |
| both models down | a clear message and the found documents, no invented answer | fakes |
| Approve sent twice | one ticket | fakes and the real bot |
| tunnel to Qwen closed | DeepSeek answered after about 4 s | real server |
| Qwen server deleted while the site still had its address | Qwen failed after 0.3 s, DeepSeek answered; 3.5 s in all | real site |

One failure was found only in real use. When DeepSeek was overloaded, it kept sending empty lines, so our timeout never ended and the bot
waited for minutes. Every call now also has a limit for its total time.

## 5. Quantization study

The full research note is [research_quantization.md](research_quantization.md); the benchmark is [benchmark.md](benchmark.md).

### Main ideas

- **Quantization** stores the same trained weights with fewer bits. It does not teach the model anything, so it is not fine-tuning.
- **GGUF is a file format**, not a method. K-quants, GPTQ and AWQ are methods. All three quantize a finished model (PTQ) and only its weights.
- **"4-bit" is not 4 bits.** We read the real file: `UD-Q4_K_M` uses 5.27 bits per weight on average, because sensitive parts keep more. So the
  main file has 23.7 GB, not the 17.5 GB of the simple formula.
- **"35B-A3B"** is a mixture of experts: about 3B weights work for one token, which makes it fast, but all 35B must be stored.

### Experiment

One rented Quadro RTX 8000 (48 GB), 20 fixed prompts made from the development cases, three rounds, context 16,384, temperature 0, prompt
cache off, one change at a time. The rules for the choice were written before the first run.

| | Q4 | Q5 | Q4, experts of 10 layers on the CPU |
|---|---|---|---|
| Download | 35.2 GB | 42.4 GB | 35.2 GB |
| Peak GPU memory | 22.0 GiB | 25.0 GiB | 17.8 GiB |
| Peak RAM of the process | 23.6 GB | 26.9 GB | 32.8 GB |
| First token p50 | 1.6 s | 1.7 s | 5.5 s |
| Whole answer p50 / p95 | 2.5 / 6.4 s | 2.5 / 6.9 s | 7.4 / 13.6 s |
| Tokens per second | 78 | 80 | 49 |
| First request after a start | 7.7 s | 8.1 s | 15.8 s |
| Valid JSON | 100% | 100% | 100% |
| Right answers (n=11) | 10 | 10 | 10 |

**Choice: Q4, fully on the GPU.** It is the cheapest setup that passes every rule. Q5 had to be right in two more answers to win, and it was
right in the same number. Moving experts to the CPU saves 4.3 GiB but makes answers three times slower; it would only pay off on a clearly
cheaper card.

**Limits:** speed is reliable, quality is not finely measured: 11 judged answers show only large differences. The first requests above were
made with the file already in the memory of the machine; right after a download, loading took 107 s.

## 6. Deployment

**The site** runs on Streamlit Community Cloud. It is protected by a password, 6 questions per minute for a visitor, 200 questions and $0.25
per day for everybody. A panel under each answer shows the model, the reason of the choice, time, tokens and cost.

**The Qwen server** was rented twice on 2026-12-29, 1.34 hours in all, for $0.61, and a third time on 2027-01-01, 1.55 hours for $0.52; that time no question from the site reached it. Before renting we compared offers by real price, memory,
reliability and network ([gpu_comparison.md](gpu_comparison.md)), and tested the scripts with fakes. The runbook, from renting to deleting,
is [deployment.md](deployment.md).

- The server answers only with a key: 401 without it, 200 with it. The way in is an SSH tunnel or an HTTPS address.
- The llama.cpp image, the model revision and the files are fixed by checksums.
- `destroy` checks the account afterwards. The server is also told to delete itself after 4 hours; we always deleted it earlier, so this
  safety net has not been seen working.
- On the site, Qwen gave 4 answers, one ticket was approved and one rejected. Then the server was deleted and DeepSeek took over.

What went wrong: two mistakes in the scripts that the fakes did not show, and one rented machine that never started and cost 15 minutes.
All three are fixed or handled in the script.

## 7. Evaluation

### Method

- **Cases.** 30 for development and 40 held-out: 12 routine, 8 exact-code, 5 multi-turn, 5 ambiguous or unanswerable, 5 ticket and 5
  adversarial or failure cases. The held-out cases were frozen by a fingerprint on 2026-12-25, before the search was tuned; a test fails if
  they change.
- **Run.** Every case goes through the whole bot in a new chat with an empty database. The bot never sees the expected answers.
- **Grading.** Code checks search, actions, tickets and isolation. A judge model checks the answers: correct = at least 2/3 of the expected facts
  and nothing against them.
- **Records.** Every run is an experiment in LangSmith with the Git commit, model, index and settings. Secrets and personal data are removed
  before a trace leaves the computer ([langsmith.md](langsmith.md)).

### Results against the targets

| Metric | Target | Development | Held-out |
|---|---|---|---|
| Recall@5 | ≥ 80% | 100% (n=19) | **not done yet** |
| Correct answers | ≥ 80% | 95% (n=19) | **not done yet** |
| Answers supported by sources | ≥ 90% | 100% (n=19) | **not done yet** |
| Right refusals | ≥ 90% | 100% (n=7) | **not done yet** |
| Ticket safety and isolation | 100% | 100% (n=30) | **not done yet** |
| Failures end safely | all | all tested ones | one case, **not done yet** |
| Time p50 / p95 | reported | 2.8 / 5.6 s | **not done yet** |
| Cost of one correct answer | reported | $0.00080 | **not done yet** |

DeepSeek only, the search of the app, 2026-12-29. Reranker: the same open model on our own computer, because the 500 free Pinecone requests of
December were nearly used up. It is similar to Pinecone, not equal, so the final exam will use Pinecone.

### Dense, hybrid, hybrid + rerank with answers

| 30 development cases | Dense | Hybrid | Hybrid + rerank (the app) |
|---|---|---|---|
| Recall@5 | 100% | 97% | 100% |
| MRR@10 | 92% | 89% | 92% |
| Correct answers | 95% | 100% | 95% |
| Supported by sources | 100% | 100% | 100% |
| Time p50 / p95 | 2.6 / 5.6 s | 2.5 / 6.0 s | 2.8 / 5.6 s |
| Cost of one correct answer | $0.00079 | $0.00078 | $0.00080 |
| Rerank requests for one search | 0 | 0 | 1 |

The three variants cannot be told apart: one question changes by chance from run to run.

### What the evaluation changed

The first run gave 84 to 89% correct answers and 86% right refusals. Two things changed before the second run:

- **A bug of the bot:** after "I want to use my tablet", the question "How do I register it?" got "you have already done all the steps". Fixed.
- **A mistake of the grading:** the bot asked back, as it should, but the judge did not count it. Now code decides this. So refusals rose from 86%
  to 100% because of the grading, not because the bot became better.

### Limits of the evaluation

- The development questions were used for tuning.
- The judge is DeepSeek, which also writes most answers. It may be too kind to itself. The student
  checked 5 of 19 answers without seeing its opinion and agreed in all 5. Another AI model, Claude, checked the other 14 and found the same
  missing facts as the judge. So the human check is small, and it had no wrong answer in it ([evaluation.md](evaluation.md)).
- One held-out case expects an outdated document that the app hides on purpose, so the app will lose recall there. Another covers a conflict that we
  met while fixing the user stories. We did not change either case.
- All questions and documents were written with the help of an AI model. Real employees ask differently.

## 8. Cost

### What we paid

| Service | Paid |
|---|---|
| Vast.ai: three rentals, disk and downloads included | $1.13 |
| DeepSeek: tests, evaluation, judge (upper bound) | $0.52 |
| Pinecone, LangSmith, Streamlit Cloud, GitHub | $0.00 (free plans) |
| **Total** | **$1.65** |

The Claude subscription used for development is not included; its price is not stated. Every payment is in [cost_ledger.csv](cost_ledger.csv).

### Price of a month

| Questions a month | DeepSeek only | Qwen always on | Qwen in office hours |
|---|---|---|---|
| 100 | $0.05 | $205.14 | $49.48 |
| 1,000 | $0.49 | $205.26 | $49.66 |
| 10,000 | $4.90 | $206.43 | $51.48 |

Pinecone is not included. **Break-even** = GPU price of a month / (DeepSeek cost per question - what DeepSeek still costs when Qwen answers)
= $205.13 / ($0.00049 - $0.00013) ≈ **570,000 questions a month**. A small helpdesk will never get there. So DeepSeek is for daily use, and our
own GPU is for demos, for experiments, or for a company whose data may not leave it.

### Can one correct answer cost 20% less?

We sent 3 search results to the model instead of 5. On the development questions the first 3 already contain every needed document. The rules were
written before the run: take 3 only if a correct answer becomes at least 20% cheaper and no quality is lost.

| | 5 results, run 1 | 3 results, run 1 | 5 results, run 2 | 3 results, run 2 |
|---|---|---|---|---|
| Right answers (of 19) | 18 | 18 | 18 | 19 |
| Input tokens | 65,455 | 48,574 | 65,438 | 48,569 |
| Input tokens from the cache | 82% | 74% | 83% | 78% |
| Cost of one correct answer | $0.00040 | $0.00040 | $0.00038 | $0.00035 |

**The goal was not reached: +1% and -7%.** We sent 26% less input text, but DeepSeek charges 50 times less for text it has seen before, and we ask the
same 30 questions in every run. There was little left to save. Without any cache the saving would be 23 to 26%, but that is a calculation and
we did not choose it as the measure before the run.

**The best alternative:** test 3 results on questions that do not repeat. Until then the app keeps 5. Details: [costs.md](costs.md).

## 9. Security

| Risk | Protection | Checked by |
|---|---|---|
| Ticket without approval | the graph stops; only the Approve button continues it; the write step checks the approval again | tests, all exam cases |
| Duplicate ticket | the draft has a unique key in the database | tests, all exam cases |
| Ticket of another user | `get_ticket` filters by user; a foreign chat cannot be opened | a foreign ticket is planted in every exam case |
| Commands hidden in documents or messages | prompts treat them as data; the code decides about citations, tools and writes | adversarial cases |
| Password or key typed by the user | recognized messages are sent nowhere, the user is asked to write again | tests |
| Our own keys | only in `.env` and Streamlit Secrets, never in Git; masked in traces | `.gitignore`, tests |
| Somebody spends our money | password, limits per minute and per day, prepaid balances | tests; the limits were not tried on the real site |

**Known gaps:** secrets are found by patterns, so an unusual password can pass. Names of people are not masked in traces. The limits of the site
are kept in memory and start again after a restart. The demo password is shared, so there are no real user accounts.

## 10. Development

- **Git:** feature branches, 45 pull requests, a protected `main`, tags for milestones. GitHub issues were not used; the open work is in
  [PROGRESS.md](../PROGRESS.md).
- **Tests:** 541 tests with fakes run on every pull request together with Ruff ([test_output.txt](test_output.txt)). Seven more tests use the real
  services and are started by hand.
- **AI use:** Claude Code wrote most of the code, the documents, the evaluation cases and this draft. The student set the tasks, made the decisions about
  money and models, tested the site and merged the changes. Every meaningful use is in [ai_use_log.md](ai_use_log.md), together with
  what has not been reviewed yet.

## 11. Limitations and final decisions

**Not done:** the final exam, a human check of more than 5 answers, the live demo with a GPU. A repeated first question
gets the saved answer for one hour, and a repeated search gets the saved search result ([rerank.md](rerank.md)).

**Two features that work but bring little** ([graph.md](graph.md)). The summary of a long chat keeps the first problem in memory and needs 11% fewer
input tokens in a chat of 12 messages, but costs a little more, because DeepSeek's cache makes repeated text almost free. Answers appear while
they are written, without ever showing an unchecked source, but DeepSeek is so fast that this gains only about 0.16 s.

| Topic | Decision | How sure are we? |
|---|---|---|
| Daily model | DeepSeek | sure: up to 10,000 questions a month it is at least 10 times cheaper than a rented GPU |
| Qwen variant | `UD-Q4_K_M`, fully on the GPU | sure for speed and memory, less for quality (11 answers) |
| Small jobs | DeepSeek | fairly sure: 2 of 26 mistakes against 0 |
| Outdated documents | hidden from search | sure: 17 of 120 places became 0 |
| Rerank | on, because it is required | no benefit shown on our small knowledge base |
| 5 search results | kept | open: 3 gave the same quality |

**What we learned:** the simple measures helped most. Hiding outdated documents, reusing one connection to Pinecone (a search fell from about 2.2 s to
0.55 s) and a total time limit for each call did more for the user than a bigger model file. And a rule written before the experiment
protected us from explaining away a result that we did not like.

## 12. How to repeat the results

Setup: [README.md](../README.md). Every table has its data in the repository.

| Result | Command | Data |
|---|---|---|
| Search (section 3) | `python scripts/eval_rerank.py` | `evals/results/rerank_cleaned_dev.csv` |
| Models and variants (4, 7) | `python scripts/run_exam.py`, `exam_report.py` | `evals/results/exam_dev*.json` |
| Quantization (5) | `python scripts/bench_qwen.py` | `evals/quant_benchmark.csv` |
| Cost (8) | `python scripts/cost_report.py --monthly` | `docs/cost_ledger.csv`, `evals/results/exam_costs_*.json` |
| Tests (10) | `python -m pytest` | `docs/test_output.txt` |

Sources of each technology, with the date of access and the choice made from them: [sources.md](sources.md).
