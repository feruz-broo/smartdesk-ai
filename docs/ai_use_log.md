# AI-use log: Claude Code

Short record of meaningful help from Claude Code: what was asked, what changed, and how it was checked or corrected. Never paste keys or passwords here.

| Date | Request | What Claude changed | Check / correction |
|---|---|---|---|
| 2026-12-19 | Create project documents from the plan and assignment | `CLAUDE.md`, `README.md`, `requirements.txt`, `.gitignore`, `PROGRESS.md` | Versions resolved together with pip; `.gitignore` tested on `.env`, `*.gguf`, `*.db-*`. Plan gaps vs PDF listed in `PROGRESS.md` |
| 2026-12-19 | Fix links after the plan was renamed to `Smart_desk.md` | Links in `CLAUDE.md`, `PROGRESS.md`, `README.md` | Searched all files for the old name |
| 2026-12-19 | Create the GitHub repository | Private repo `smartdesk-ai`, first commit; noreply email for commits | Local and remote commits compared |
| 2026-12-19 | Create `.venv` and install packages | `.venv` with 17 pinned packages | `pip check`, imports, `pytest`/`ruff`/`streamlit` versions |
| 2026-12-19 | Rule: ask twice before big changes or deletions | Guardrail in `CLAUDE.md` | Requested by the student |
| 2026-12-22 | Create the folder structure | `src/` packages, `data/`, `scripts/`, `tests/`, `evals/`, `docs/`, `deploy/`, `.github/workflows/` | `import src.graph` etc. works |
| 2026-12-22 | Where to keep an API key | `.env.example` template and local `.env` | `git check-ignore` confirms `.env` stays out of Git |
| 2026-12-22 | Create the cost ledger | `docs/cost_ledger.csv` (header only), `docs/cost_ledger.md` | Read with pandas; no spending recorded yet |
| 2026-12-22 | Create this log | `docs/ai_use_log.md` | |
| 2026-12-22 | Make the repo public and protect `main` | Visibility public; protection: PR required, 0 approvals, admins included, no force-push or deletion | History scanned for secrets first; settings read back from GitHub API |
| 2026-12-22 | Write 25–40 synthetic IT documents | 32 documents in `data/kb/`, `data/README.md` with conflicts and overlaps | Script checked metadata, unique IDs, cross-references, headings, token sizes; 0 errors |
| 2026-12-22 | Create `data/manifest.csv` | `scripts/build_manifest.py` reads each document's metadata and writes the manifest | 32 rows, unique IDs, all paths exist, rerun gives identical file, Ruff clean |
| 2026-12-24 | Create `data/service_status.json` | Synthetic fixture: 6 services (vpn, wifi, email, printing, accounts, company_portal), aliases, status, related error codes and docs | Script checked valid JSON, allowed statuses, unique names and aliases, error codes and doc IDs exist in the KB; first draft had 2 wrong error codes and a JSON quote error, both fixed |
| 2026-12-24 | Step 2: read → normalize → split by headings → split by tokens | `src/retrieval/chunking.py`, `src/config.py` (chunk settings), `scripts/ingest.py` (prints chunk stats), `tests/test_chunking.py`, `pyproject.toml` (pytest path, Ruff) | 13 tests pass, Ruff clean. First version cut a numbered list mid-sentence; changed to split long paragraphs by lines first. Found that 300 and 500 tokens give the same chunks (open question) |
| 2026-12-24 | Chunking option B | Neighbouring small sections merged up to the size limit; document title at the start of every chunk; `section` lists the merged headings | 15 tests pass, Ruff clean. 500 tokens → 33 chunks, 300 → 47, 200 → 67. One new test had wrong test data (sections too big to merge), fixed |
| 2026-12-24 | Chunk size 300–600, overlap 10–15%, check 2 settings | `src/config.py` limits and overlap ratio 12%; `validate_chunk_settings`; `scripts/compare_chunking.py` → `docs/chunking_comparison.md` | 22 tests pass, Ruff clean; 200 tokens and 20% overlap are rejected. Retrieval quality not measured yet (needs Pinecone) |
| 2026-12-24 | Chunk metadata: doc_id, chunk_id, title, section, source, version, category, effective_date, content_hash | `src/retrieval/metadata.py` (Pydantic models, chunk ID, hash), `scripts/ingest.py --show` prints metadata, `tests/test_metadata.py` | 31 tests pass, Ruff clean; metadata of every chunk matches `data/manifest.csv`; IDs unique for 300 and 500 |
| 2026-12-24 | Sync with Pinecone: deterministic IDs, batch upsert, skip unchanged (hash), delete stale | `src/retrieval/sync.py`, `src/retrieval/pinecone_store.py`, `ingest.py --plan`, `tests/test_sync.py` | 45 tests pass, Ruff clean; Pinecone API checked in the installed package 11.1.0, not from memory; no real upload (no embedding model yet). Claude first wrote `ingest.py` with Windows line endings (CRLF) and an unreadable traceback, both fixed |
| 2026-12-24 | Separate Pinecone namespaces `dev` and `test` | `config.PINECONE_NAMESPACES`, `validate_namespace` in sync and Pinecone adapter, `--namespace` choices in `ingest.py`, 9 new tests | 54 tests pass, Ruff clean; `--namespace prod` rejected by argparse. Nothing uploaded to Pinecone |
