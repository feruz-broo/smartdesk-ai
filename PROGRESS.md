# Progress: SmartDesk AI

Step numbers match [Smart_desk.md](Smart_desk.md). Tick a box only when the work is done and checked.

**Last updated:** 2027-01-01
**Current stage:** Week 4. Done: Steps 0–19, 21, 23. Open: 20 (final exam), 22, 24, tag `v1.0`
**Next action:** see "What is left". Only tasks from `Smart_desk.md`, nothing extra
**Spent so far:** about $1.65 (DeepSeek $0.52, Vast.ai $1.13, Pinecone free tier; see `docs/cost_ledger.csv`). The instructor approved the GPU money (told by the student, 2026-12-29)

## What is left

| Task | Who | Waits for |
|---|---|---|
| 20c. Final exam: 40 held-out cases, each variant once (`run_exam.py --final`) | Claude | the student's yes (limit 15 cents) and the new Pinecone rerank limit in January; check the limit first |
| 22. Compare with the targets, say when rerank is not needed, fill every "not done yet" in the report, README and `docs/evaluation.md` | Claude | 20c |
| 24b. Read the report (`docs/report.md`) | student | - |
| 24e. Links or screenshots of the LangSmith experiments | student, with help | - |
| 24f. Live demo for the instructor; Qwen needs a rental, about $0.40 (`docs/rental_plan.md`, stage C) | both | a date and the student's yes |
| Look at a live answer on the site: it was tested with fakes and the real model, not yet in a browser | student | - |
| Remove `QWEN_BASE_URL` and `QWEN_API_KEY` from Streamlit Secrets: the server is deleted (not confirmed) | student | - |
| Tag `v1.0` | Claude | all of the above |

Not known yet: the dates of submission and demo. If they are before the new rerank limit, all exam variants run with the local reranker, and the report says so.

## Step 0: Preparation

- [x] Write the plan
- [x] Create `CLAUDE.md`, `README.md`, `requirements.txt`, `.gitignore`, `PROGRESS.md`
- [x] `git init` and private GitHub repository `smartdesk-ai`
- [x] Repository made public; `main` protected (PR required, no force-push, no deletion)
- [x] Create `.venv` and install the requirements
- [x] Create the folder structure
- [x] Create `.env.example` and local `.env`
- [x] Accounts and keys: Pinecone, DeepSeek, LangSmith, Vast.ai
- [x] `docs/cost_ledger.csv`
- [x] `docs/ai_use_log.md`
- [x] Budget approved by the instructor

## Week 1: Foundation (`v0.1`)

- [x] 1a. Knowledge base: 32 documents in `data/kb/`, conflicts listed in `data/README.md`
- [x] 1b. `data/manifest.csv` (32 rows, built by `scripts/build_manifest.py`)
- [x] 1c. `data/service_status.json` (6 services, 4 status types)
- [x] 2. Ingestion script; two chunk sizes tested
  - [x] 2a. Read → normalize → split by headings → split by tokens → merge small sections (`src/retrieval/chunking.py`, 15 tests)
  - [x] 2b. Chunk size 300–600, overlap 10–15% (enforced), 300 vs 500 compared on chunk statistics (`docs/chunking_comparison.md`)
  - [x] 2b-quality. Recall@5 / MRR@10 for 300 vs 500 on the dev cases (`scripts/eval_chunk_sizes.py`, `docs/chunk_size_quality.md`): a tie (1.0 / 1.0 for both), 500 kept; 300 sends ~32% fewer tokens. 300 chunks uploaded to namespace `test` with the student's approval
  - [x] 2c. Chunk metadata (9 fields from the plan), deterministic IDs `KB-VPN-002#000`, content hash (`src/retrieval/metadata.py`)
  - [x] 2d. Sync logic: deterministic IDs, batch upsert, skip unchanged (by hash), delete stale (`src/retrieval/sync.py`, `src/retrieval/pinecone_store.py`, tested with fakes); real upload in Step 3b
  - [x] 2e. Separate namespaces `dev` and `test`: only these two are allowed (`config.validate_namespace`), `--namespace` in `ingest.py`; tested with fakes; both filled since Step 3b and 2b
- [x] 3. Basic dense RAG with citations
  - [x] 3a. Embedding model chosen and fixed: `llama-text-embed-v2`, 1024 dimensions, cosine (`src/config.py`, `src/retrieval/embeddings.py`, 7 tests)
  - [x] 3b. Index `smartdesk-kb` created (serverless aws us-east-1, 1024, cosine, deletion protection on); 33 chunks uploaded to `dev` with `ingest.py --upload`; re-run plan shows unchanged 33; real searches return the right documents first
  - [x] 3c. `search_knowledge_base(query, filters)` → ranked chunks + citation IDs (`src/tools/search_knowledge_base.py`, filters category/doc_id/version, top_k 5 (max 25), `scripts/search.py`; 20 tests with a fake index). Checked on real Pinecone after 3b
  - [x] 3d. Simple LLM answer with citations (DeepSeek), tested with fakes; run once by the student with real DeepSeek (VPN-403 question: correct answer citing KB-VPN-002#000, 2174/173 tokens)
- [x] 4. Basic Streamlit chat: `app.py` (UI only) + `src/chat.py`; `st.chat_message`, `st.chat_input` (max 1000 chars), history in `st.session_state`, "New chat" button, sources and session cost shown; 7 tests incl. Streamlit `AppTest`. Memory added in Step 8
- [x] 5. Architecture diagram and comparison of at least 3 GPU offers
  - [x] 5a. Architecture diagram (`docs/architecture.md`, Mermaid): target architecture with built/planned parts marked, what works today, ticket approval sequence, component table
  - [x] 5b. 5 live Vast.ai offers compared (24/32/48/48/80 GB) in `docs/gpu_comparison.md`; real price = GPU + 100 GB disk, download cost counted; `scripts/vast_offers.py` (read-only, no key); nothing rented
- [x] Tag `v0.1` (2026-12-25, on `main` after PR #16; also contains Step 6 and the frozen eval cases)

## Week 2: Advanced agent (`v0.2`)

- [x] 6. Hybrid search
  - [x] 6a. Sparse/BM25 search (`src/retrieval/sparse.py`, `scripts/search.py --mode sparse`)
  - [x] 6b. Fusion choice: dense + BM25 merged with RRF (`docs/hybrid_search.md`); the answer and the chat use it
  - [x] 6c. Weights tuned on the dev cases only: dense 1.0, BM25 0.5 (`scripts/tune_hybrid.py`, `evals/results/hybrid_weights_dev.csv`)
- [x] 7. Reranking and one query rewrite
  - [x] 7a. Rerank 20 hybrid candidates with Pinecone `bge-reranker-v2-m3`, top 5 to the LLM, hybrid order as fallback (`src/retrieval/rerank.py`, `docs/rerank.md`)
  - [x] 7b. Outdated documents left out by default, category/version filters, deduplication (`src/retrieval/cleanup.py`, `docs/rerank.md`); the category is not chosen automatically (reason in `docs/graph.md`)
  - [x] 7d. Reserve for experiments: the same rerank model on our own computer (`scripts/local_rerank.py`), off by default; similar to Pinecone, not equal
  - [x] 7c. At most one query rewrite when the best rerank score is below 0.25 (`src/retrieval/rewrite.py`, `docs/rerank.md`); ran twice with real DeepSeek in the Step 8 check, benefit not measured
- [x] 8. LangGraph graph with memory and approval (`src/graph/`, `docs/graph.md`, diagram exported from code); checked with real DeepSeek on 8 dev messages (`scripts/check_graph.py`)
- [x] 9. Service status and ticket tools (`src/tools/service_status.py`, `src/tools/tickets.py`), built together with Step 8 because the graph needs them
- [x] 10. DeepSeek provider
  - [x] 10a. One interface: `invoke(messages, options)`, `health()`, usage with cost, normalized errors (`src/providers/`, `docs/providers.md`, `scripts/check_provider.py`); `health()` checked on the real API, `invoke()` in the Step 11 check
  - [x] 10b. Model ID, prices, JSON/tools support and rate limits documented in the config (`src/config.py`, table in `docs/providers.md`); checked in the DeepSeek docs and with the real model list
- [x] 11. User stories checked with real DeepSeek, 5 runs of 18 messages, 90 of 90 after the fixes (`docs/user_stories.md`, `scripts/check_stories.py`); "Qwen unavailable" works since Step 14, checked with a real server on 2026-12-29
- [x] Tag `v0.2` (2026-12-30)

## Week 3: Deployment

- [x] 12. Tests with mocks and deployment scripts ready before renting
  - [x] 12a. All tests on mocks: internet blocked in tests (`tests/conftest.py`), Qwen provider tested with a fake llama-server (`src/providers/qwen.py`, `tests/test_qwen.py`)
  - [x] 12b. Model card studied (`docs/qwen_model_card.md`); GPU memory estimate corrected
  - [x] 12c. Deployment script `deploy/vast.py` + `deploy/start_qwen.sh` (`docs/deployment.md`); used in two real rentals on 2026-12-29
- [x] 13. Qwen running on Vast.ai with authentication; teardown tested (2026-12-29, RTX 8000, 40 minutes, $0.39; `docs/deployment.md`)
- [x] 14. Model router and fallback for every model call (`src/router.py`, `src/privacy.py`, `docs/router.md`), tested with fakes and with a real Qwen server; the choice of model per job checked on the dev cases (20d), except for complex questions
- [x] 15. Quantization benchmark: 2 variants plus 1 optimization
  - [x] 15a. Program, 20 fixed prompts and rules before the first run (`scripts/bench_qwen.py`, `evals/bench_prompts.yaml`, `docs/benchmark.md`), plan of the rental (`docs/rental_plan.md`); tested with fakes only
  - [x] Free rehearsal with the real Q4 model on the student's computer: the program works (`docs/benchmark.md`); not a result for the comparison
  - [x] 15b. Measurements on a rented server: Q4, Q5, Q4 with 10 layers of experts on the CPU (`evals/quant_benchmark.csv`)
  - [x] 15c. Answers judged (10 of 11 right in every setup, $0.007); choice: `UD-Q4_K_M` fully on the GPU (`docs/benchmark.md`)
- [x] 16. Research note (`docs/research_quantization.md`): theory, the real tensor types in our Qwen files, answers to the 5 questions; our own measurements are in `docs/benchmark.md`
- [x] 17. LangSmith traces with secrets redacted (`src/tracing.py`, `docs/langsmith.md`): 21 tests and traces of real DeepSeek and Qwen answers from the site looked at (`docs/hosting.md`)
- [x] 18. Streamlit deployed
  - [x] 18a. App ready for hosting: password, limits per minute and per day, source cards, service check, "resettable demo" label (`docs/hosting.md`, `tests/test_hosting.py`)
  - [x] 18b. Online on Streamlit Community Cloud: <https://smartdesk-ai-hfyaacpcue46qy4a2ynbwe.streamlit.app/>; a question and a ticket draft worked with real services (`docs/hosting.md`)
  - [x] 18c. A ticket approved on the real site (`T-000001`)
  - [x] 18d. The site answered with Qwen on the rented server, 2026-12-29 (`docs/hosting.md`)

## Week 4: Evaluation and delivery (`v1.0`)

- [x] 19. 50 scenarios labeled and frozen. **Do this before tuning search in steps 6–7**
  - [x] 19a. 10 dev + 40 held-out cases in `evals/` (mix from the plan), held-out frozen by fingerprint + test, committed before any tuning
  - [x] 19a+. 20 more dev cases (DEV-11 ... DEV-30), added after 6c and 2b; now 30 dev + 40 held-out, held-out unchanged
  - [x] 19b. Two LangSmith datasets, `smartdesk-ai-dev` (30) and `smartdesk-ai-heldout` (40), read back and equal to `evals/` (`scripts/upload_dataset.py`, `src/eval_dataset.py`, 7 tests)
  - [x] 19c. Student review of the dev cases, 2026-12-29: DEV-01 to DEV-20 read in a short Russian version, no changes; DEV-21 to DEV-30 not read, by the student's choice. DEV-15 stays as it is, although the bot cannot know one of its facts
- [ ] 20. Experiments: RAG, routing, reliability, traffic (`docs/evaluation.md`)
  - [x] 20a. Exam program: plays a case, grades it, LangSmith experiment, human check (`src/exam.py`, `scripts/run_exam.py`, `scripts/exam_report.py`, 22 tests with fakes); rules fixed before the first run
  - [x] 20b. Trial on 6 dev cases, then all 30 in three search variants, two fixes, all 30 again: the app is right in 18 of 19 answerable cases, tickets and isolation 100% (`docs/evaluation.md`, 2026-12-29)
  - [ ] 20c. Final exam on the 40 held-out cases (January: rerank limit)
  - [x] 20d. Qwen / DeepSeek / router on the 30 dev cases, 2026-12-29: 18, 18 and 19 of 19 right; Qwen misunderstood the user in 2 of 26, so small jobs stay with DeepSeek (`docs/evaluation.md`)
  - [x] 20e. Reliability with fakes; traffic forecast (`scripts/cost_report.py`, `docs/costs.md`)
  - [x] 20f. Search connection is reused: about 2.2 s → 0.55 s per search
- [x] 21. Cost calculations
  - [x] 21a. Spending, cost per right answer, GPU against API, break-even (`docs/costs.md`, `scripts/cost_report.py`)
  - [x] 21b. 20% cheaper per right answer: **not reached**. 3 instead of 5 search results: +1% and -7% with the real cache, same quality; the app keeps 5 (`docs/costs.md`, section 4)
- [ ] 22. Results compared with targets
- [x] 23. Tests and GitHub Actions
  - [x] 23a. Unit tests with fakes (541), including the Streamlit app and simulated outages
  - [x] 23b. GitHub Actions: Ruff + tests with fakes for every pull request (`.github/workflows/tests.yml`)
  - [x] 23c. Integration tests (`tests/test_integration.py`): real Pinecone search and DeepSeek `health()` passed; the real answer of DeepSeek passed on 2026-12-30, the real answer of Qwen on the student's computer on 2026-12-27 (`docs/benchmark.md`)
- [ ] 24. README, technical report (8–12 pages), demo and backup recording
  - [x] 24a. README: model versions, runbook of the Qwen server, results on the dev cases
  - [ ] 24b. Technical report: draft ready (`docs/report.md`); the held-out results are missing and the student has not read it yet
  - [x] 24c. Backup video recorded by the student, 2026-12-29 (not in the repository)
  - [x] 24d. Output of the tests saved (`docs/test_output.txt`)
  - [ ] 24e. Links or screenshots of the LangSmith experiments
  - [ ] 24f. Live demo for the instructor
- [ ] Tag `v1.0`

## In the assignment PDF but missing from the plan

- [x] Cache embeddings by content hash (Module 06): only changed chunks are embedded (Step 2d)
- [x] Cache safe search results with expiry (Module 06): one hour, new search after any change of the documents (`src/search_cache.py`, 9 tests)
- [x] Daily usage limits, request rate limits and spending alerts (Module 06): `src/limits.py`, the alert is a warning in the sidebar and in the log
- [x] Summarize long chat history to save tokens (Module 06): 11% fewer input tokens in a chat of 12 messages, but not cheaper (`docs/graph.md`)
- [x] Stream answers in the chat where practical (Module 09): only the checked part is shown (`safe_part` in `src/answer.py`)
- [ ] Human review of a sample of answers; calibrate the LLM judge if one is used (Module 08). Partly done: the student checked 5 of 19 answers (`evals/results/review.csv`, 5 of 5 as the judge), Claude the other 14 (`review_claude.csv`, not a human check); see `docs/evaluation.md`
- [x] For each major technology, cite the docs used, the access date and one design choice (Module 12): `docs/sources.md`

## Problems and open questions

| Date | Problem | Status |
|---|---|---|
| 2026-12-25 | Plan says Qwen Q4 weights ≈ 17.5 GB → 24 GB VRAM. Real `UD-Q4_K_M` files are 35.2 GB (32.8 GiB); even the smallest useful quant (IQ2_M, 24.8 GiB) does not fit 24 GB | solved 2026-12-25: 48 GB GPU class chosen (`docs/gpu_comparison.md`); fits Q4 and Q5 for Step 15 |
| 2026-12-25 | GPU money (Vast.ai credits, ≈ $5–10) deferred by the student until Week 3 (Step 13). Before that, ask the instructor: (1) budget approval, (2) are GPU credits provided by the course, (3) is a smaller model allowed if needed | solved 2026-12-29: budget approved by the instructor (told by the student), $12 added to Vast.ai, $0.61 used |
| 2026-12-24 | Sections are small (median 52 tokens, max 169), so chunk sizes 300 and 500 give identical chunks (157). 35 chunks are under 30 tokens. Options: keep, or merge small neighbouring sections up to the size limit | solved 2026-12-24: option B (merge small sections) chosen by the student |
| 2026-12-25 | BM25 weight (0.5) and chunk size (500) were to be checked again after Step 7; on 30 dev cases the rules preferred 0.25 and 300 by one or two cases | open: not repeated, said so in `docs/report.md`. If at all, only before the final exam |

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-19 | Python 3.11 with pinned package versions | Reproducible setup is required |
| 2026-12-24 | Chunking option B: merge neighbouring small sections of a document up to the size limit; every chunk starts with the document title | Sections alone were tiny (median 52 tokens) and 300/500 gave identical chunks; now 500 → 33 chunks, 300 → 47 |
| 2026-12-24 | Chunk ID = `doc_id#index` (e.g. `KB-VPN-002#000`); content hash = sha256 of text + all metadata; `source` = file path as in the manifest | Same input always gives the same ID; a metadata-only change (new version) still triggers re-upload |
| 2026-12-24 | Sync order: upsert new/changed first, then delete stale; refuse an empty chunk list or duplicate IDs; embedding function passed in, only new/changed chunks are embedded | No moment with chunks missing; a bug cannot wipe the namespace; unchanged chunks cost nothing to re-run |
| 2026-12-24 | Namespaces: `dev` = working copy for the app and dev tuning; `test` = sandbox for integration tests and experiments; any other name (also the empty default) is refused | Experiments and tests cannot break the app's data; a typo cannot create a third namespace |
| 2026-12-24 | Embedding model `llama-text-embed-v2` (Pinecone hosted), dimension 1024, metric cosine, truncate NONE; chosen by the student | Free on Starter up to 5M tokens/month (corpus ≈ 9.2k tokens per full upload) and Starter blocks instead of billing; 2048-token input fits 600-token chunks (multilingual-e5-large allows 507); no new API key; sparse model and reranker in the same service for steps 6–7. Alternatives checked: multilingual-e5-large ($0.08/1M), OpenAI text-embedding-3-small ($0.02/1M, new key). Quality to be confirmed with Recall@5 on dev questions |
| 2026-12-24 | `search_knowledge_base`: Pydantic arguments (unknown filter fields refused), filters category/doc_id/version as `$eq`, top_k 5 by default and at most 25, `citation_id` = `chunk_id`, results sorted by score in code | Strict arguments stop bad LLM tool calls; 5 matches Recall@5; 25 leaves room for rerank candidates (Step 7); citations can only be IDs that were retrieved |
| 2026-12-24 | Default chunk size 500, overlap 12% (provisional) | At 500 only 1 document is split, at 300 there are 15; final choice after Recall@5 in Step 3 |
| 2026-12-25 | Chunk size 500 confirmed | Dev cases: 300 and 500 both Recall@5 1.0 / MRR@10 1.0 (by document); the rule fixed before the run keeps 500 on a tie. 300 would send ~32% fewer tokens (≈ $0.00014 less per answer); reconsider after Step 20 |
| 2026-12-24 | Answer LLM: DeepSeek `deepseek-flash`, thinking off, temperature 0.2 (0 since 2026-12-26), max 800 tokens, 5 chunks; citations checked in code | Cheapest current DeepSeek model ($0.30/$1.20 per 1M in/out at peak). Unknown citation IDs are removed; an answer with no valid citation is replaced by a "not found, create a ticket" message |
| 2026-12-25 | GPU: one 48 GB card, on-demand; first choice the cheapest 48 GB offer by real price (Quadro RTX 8000 $0.296/h at the snapshot), else RTX A6000; exact machine chosen at rental time | Smallest class that runs Q4_K_M and Q5_K_M fully on the GPU (Step 15 needs the same hardware); costs about the same as a 24 GB 3090 that would need slow CPU offload; 80 GB is 3× the price. Estimate ≈ 16 GPU hours ≈ $5–10 |
| 2026-12-24 | Chat: logic in `src/chat.py`, `app.py` only draws; history only in the browser session; earlier turns not sent to the LLM; provider errors shown by type only; Streamlit usage statistics off | Easy to test without a browser; memory belongs to LangGraph (Step 8); error text from the provider could echo request data; no data sent to Streamlit's telemetry |
| 2026-12-25 | Sparse search = BM25 computed locally in Python from `data/kb` (k1 1.5, b 0.75); codes like `VPN-403` kept whole and also split into `vpn`, `403`; small English stopword list | Free, no key, nothing to re-upload; same chunk IDs as Pinecone. A Pinecone sparse index or hybrid (dotproduct) index would mean a new index. Whole codes separate `VPN-403` from `SW-403`; the parts still match "VPN error 403". Fusion method: see next row |
| 2026-12-25 | Hybrid = dense (Pinecone) + BM25 (local) merged with reciprocal rank fusion, k 60, 20 candidates each, weights 1.0/1.0; the answer and the chat use it | A single hybrid Pinecone index must use `dotproduct` (Pinecone docs), but ours is `cosine`: that would mean a new index and a full re-upload. RRF is free, ignores the different score scales (cosine ≈ 0.1–0.5, BM25 ≈ 1–15), and each search stays testable on its own. Details in `docs/hybrid_search.md` |
| 2026-12-25 | Evaluation cases in YAML (`evals/dev_cases.yaml`, `evals/heldout_cases.yaml`), checked by Pydantic; held-out frozen by a sha256 fingerprint of the content (`evals/heldout.sha256`) and a test; retrieval metrics use all user turns joined as the query | Readable for the student; comments and formatting can change without breaking the freeze, but any change to a case fails the test. Cases were written by Claude from the KB and include version/obsolete traps, 2 Russian questions, ticket approval/idempotency/isolation and one fault-injection case |
| 2026-12-25 | RRF weights dense 1.0 / BM25 0.5 | Tuned on 8 dev cases: 1.0/1.0 ranked the right chunk 2nd in 2 cases; 1.0/0.5 ranked all 8 first. Tie-break "closest to the start" added after the first run (documented in `docs/hybrid_search.md`). Weak evidence: every setting had Recall@5 = 1.0 on dev |
| 2026-12-25 | 30 dev cases instead of 10; BM25 weight 0.5 and chunk size 500 kept until a re-check after Step 7 | On 24 measurable cases the rules now pick weight 0.25 (Recall@5 1.000 vs 0.979, same as dense only) and size 300, but the gaps are one or two cases and Step 7 changes the order again. Details in `docs/hybrid_search.md` and `docs/chunk_size_quality.md` |
| 2026-12-25 | Rerank with `bge-reranker-v2-m3` on 20 candidates, 5 to the LLM; used in the app although our own rule said no | Free (500 requests a month, blocked above that). Dev: Recall@5 0.979 → 1.000, MRR@10 0.917 → 0.875. The rule needed both not to fall; kept because the assignment requires reranking. Details in `docs/rerank.md` |
| 2026-12-25 | The app searches only `current` documents; the outdated list comes from `data/kb`, not from Pinecone metadata | No re-upload needed. Dev: outdated chunks in the top 5 fell 17 → 0, MRR@10 0.875 → 0.938, Recall@5 stayed 1.000. Old documents are still found by `doc_id` or `version` |
| 2026-12-25 | Weak evidence = best rerank score below 0.25; then one LLM rewrite and one more search | Below 0.25 are 5 of 6 dev cases without an answer and 2 of 24 with one. Chosen after seeing the scores. No loop in the code, so never more than one rewrite |
| 2026-12-29 | Qwen variant: `UD-Q4_K_M`, fully on the GPU | Q5 gave the same quality on 11 judged answers and needs 3 GiB more; experts on the CPU make answers 3 times slower on the same card |
| 2026-12-30 | Search results are saved for one hour; a change of the documents makes them invalid; never used in experiments | Saves rerank requests (500 a month); old results would falsify the exam |
| 2026-12-30 | While an answer is written, only its checked part is shown (`safe_part`) | A citation that was not retrieved must never appear on the screen, not even for a moment |
| 2026-12-30 | A long chat gets a short summary after 12 messages; the last 6 stay as they are; error codes are checked by code | The bot remembers the first problem. Not cheaper with DeepSeek, because repeated input is almost free there |

## Work log

| Date | Done | Next |
|---|---|---|
| 2026-12-19 | Project documents, GitHub repository and `.venv` created | Folders, `.env.example`, logs |
| 2026-12-22 | Folders, `.env.example`, cost ledger and AI-use log created | Step 1: knowledge base |
| 2026-12-22 | Repo public, `main` protected; 32 knowledge base documents | Manifest, service status |
| 2026-12-22 | `data/manifest.csv` generated from document metadata | Service status file |
| 2026-12-24 | `data/service_status.json` fixture: 6 services | Step 2: ingestion |
| 2026-12-24 | Chunking: read, normalize, split by headings then tokens | Chunk size decision |
| 2026-12-24 | Chunk settings limited to plan range; 300 vs 500 compared (47 vs 33 chunks) | Chunk metadata and IDs |
| 2026-12-24 | Chunk metadata, IDs and content hash | Pinecone upsert |
| 2026-12-24 | Sync: batch upsert, skip unchanged by hash, delete stale; `ingest.py --plan` (read-only compare) | Namespaces `dev` and `test` |
| 2026-12-24 | Namespaces `dev` and `test` enforced in code | Step 3: embedding model, index, first upload |
| 2026-12-24 | Embedding model fixed: llama-text-embed-v2, 1024, cosine | Step 3b: index and first upload |
| 2026-12-24 | Tool `search_knowledge_base` with filters and citation IDs (tested with fakes) | Step 3b: create index, first upload to `dev`, then try real search |
| 2026-12-24 | Step 3d: simple answer with citations (`src/answer.py`, `src/providers/deepseek.py`, `scripts/ask.py`), tested with fakes | Step 3b: create index, first upload to `dev`, then try search and answer for real |
| 2026-12-24 | Step 3b: index created, 33 chunks in `dev` (~9.2k embedding tokens, free); real search checked | Try `ask.py` with DeepSeek, then Step 4 |
| 2026-12-24 | Step 4: Streamlit chat with history and "New chat" | Step 5: architecture diagram, GPU comparison |
| 2026-12-25 | Step 5a: architecture diagram | Step 5b: GPU comparison |
| 2026-12-25 | Step 5b: GPU comparison, 48 GB class chosen | Tag `v0.1`, Step 6 |
| 2026-12-25 | Step 6a: sparse/BM25 search, 10 tests | Step 6b: fusion choice |
| 2026-12-25 | Step 6b: hybrid search with RRF, 8 tests | Step 19 (freeze eval cases), then 6c |
| 2026-12-25 | Step 19a: 50 eval cases frozen; Step 6c: weights tuned on dev (1.0 / 0.5) | Step 7 |
| 2026-12-25 | Step 2b quality: 300 vs 500 on dev (tie, 500 kept); Step 2 and Step 3 checked off | Step 7 |
| 2026-12-25 | 20 dev cases added (30 total); weights and chunk size re-checked, settings unchanged | Step 7, then re-check both settings |
| 2026-12-25 | Step 7a: rerank in search, answers and chat; measured on dev | Step 7b: version filter and deduplication |
| 2026-12-25 | Step 7b: outdated documents filtered out, deduplication | Step 7c: one query rewrite |
| 2026-12-25 | Step 7c: one query rewrite when the evidence is weak | Re-check BM25 weight and chunk size, then Step 8 |
| 2026-12-25 | Step 8: LangGraph graph, memory, approval, limits; Step 9 tools | Real DeepSeek check, then Step 10 |
| 2026-12-26 | Step 10a: one provider interface, normalized errors, health check | Step 10b: document limits in the config |
| 2026-12-26 | Step 10b: DeepSeek facts and limits in the config | Re-check BM25 weight and chunk size, then Step 11 |
| 2026-12-26 | Step 11: user stories checked, two prompts fixed | Re-check BM25 weight and chunk size, then tag `v0.2` |
| 2026-12-26 | Ticket details question, current policy next to older documents, temperature 0, repeated story runs | Re-check BM25 weight and chunk size (rerank requests of December are mostly used), then tag `v0.2` |
| 2026-12-26 | Step 12a–b: Qwen provider with a fake server, no internet in tests, model card | Step 12c: deployment script; BM25 and chunk size re-check, tag `v0.2` |
| 2026-12-26 | Step 12c: deployment scripts, GPU search hides cards that cannot run our image, cost estimate corrected | Step 13 (with approval); BM25 and chunk size re-check, tag `v0.2` |
| 2026-12-26 | Step 14: model router, fallback for every call, pause after errors, secrets are not sent | Step 23 or 17; BM25 and chunk size re-check, tag `v0.2` |
| 2026-12-26 | No repeated advice after "That did not work", error codes are always searched; English stories 48 of 48 | Step 23 or 17; BM25 and chunk size re-check, tag `v0.2` |
| 2026-12-27 | Step 17: LangSmith traces; Step 19b: evaluation cases uploaded as two LangSmith datasets | Step 18 or the DeepSeek part of Step 20 |
| 2026-12-27 | Step 18a: password, usage limits, source cards, service check | Step 18b: put it online |
| 2026-12-27 | Step 18b–c: the app is online, put there by the student; a ticket approved there | DeepSeek part of Step 20 |
| 2026-12-27 | Step 20a: exam program; Step 16: research note about quantization | Step 20b: paid trial on 6 dev cases (waits for approval) |
| 2026-12-27 | Local reranker as a reserve for experiments; Vast.ai account, API key and SSH key ready (no money, nothing rented) | Step 15 benchmark program (free) or Step 20b: paid trial (both wait for approval) |
| 2026-12-27 | Step 15a: benchmark program and rental plan | Free rehearsal with Qwen on the student's computer; the rental only when the student says so |
| 2026-12-27 | Rehearsal of the benchmark with the real Qwen at home (free) | Rental 1 (steps 13 and 15) only when the student says so; Step 20b paid trial waits for approval |
| 2026-12-29 | First rental: Step 13 done, Step 15 measured, server deleted | Step 15c: judge the answers (waits for approval), then Step 20b |
| 2026-12-29 | Step 15 finished: answers judged, `UD-Q4_K_M` chosen | Step 20b: paid trial on 6 dev cases (waits for approval) |
| 2026-12-29 | Step 20b: all dev cases, two bot errors fixed (endless waiting for a busy DeepSeek, DEV-23); plan for the second rental | January: search re-check, final exam; then the rental, after the student's yes |
| 2026-12-29 | Second rental: the site with Qwen (18d), Qwen / DeepSeek / router (20d), video recorded by the student; server deleted | January: search re-check, tag `v0.2`, final exam |
| 2026-12-29 | Step 21a: spending, cost per right answer, break-even | Step 21b (waits for approval) |
| 2026-12-30 | Step 21b: 20% goal not reached; Step 23 finished; tag `v0.2`; Step 24: draft of the report, README | The student reads the report; final exam (20c), Step 22 |
| 2026-12-30 | Three gaps from the assignment PDF: saved search results (one hour), sources (`docs/sources.md`), sheet for the human check | Summary of long chats, live answers |
| 2026-12-30 | Summary of long chats and live answers, checked with the real DeepSeek ($0.042): both work, both bring little (`docs/graph.md`) | Check of the judge |
| 2026-12-30 | Check of the judge: 5 answers by the student, 14 by Claude (`docs/evaluation.md`) | See "What is left" |
| 2027-01-01 | Third rental for the instructor's test: Qwen was ready, but the site was not connected to it (no question reached the server); server deleted. The RAG documents were prepared as a ZIP for the instructor | See "What is left" |
