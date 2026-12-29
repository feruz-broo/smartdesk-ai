# SmartDesk AI

[![tests](https://github.com/feruz-broo/smartdesk-ai/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/feruz-broo/smartdesk-ai/actions/workflows/tests.yml)

An IT support assistant for a fictional small company. It answers questions about VPN, Wi-Fi, email, printers, passwords and software setup from a trusted knowledge base, cites its sources, and creates a support ticket only after the user approves it.

> **Status: in development.** The chat works with the DeepSeek API, also [online](https://smartdesk-ai-hfyaacpcue46qy4a2ynbwe.streamlit.app/) (password needed). The Qwen server was rented and measured on 2026-12-29 and then deleted, so the online demo uses DeepSeek. Not done yet: the final evaluation. Details: [PROGRESS.md](PROGRESS.md).

## Features

- **Cited answers:** hybrid search (meaning + exact keywords) with reranking, so error codes such as `VPN-403` are found
- **Honest refusals:** says so when the knowledge base has no answer
- **Safe tickets:** draft, then approve or reject, then exactly one ticket
- **Service status:** answers "is the VPN down?" from a made-up status file
- **Model router:** Qwen and DeepSeek behind one interface, with one fallback if a model fails. While no Qwen server is rented, DeepSeek answers everything
- **Traces:** every step of every question in LangSmith, without passwords, emails, phone numbers and user IDs ([docs/langsmith.md](docs/langsmith.md))
- **Protected demo:** password, limits per minute and per day ([docs/hosting.md](docs/hosting.md))
- **Secrets stay here:** a message with a recognized password, key or card number is not sent to any service

## Architecture

The Qwen server runs only while it is rented. More diagrams: [docs/architecture.md](docs/architecture.md).

```mermaid
flowchart LR
    U[User] --> S[Streamlit UI]
    S --> G[LangGraph agent]
    G --> P[(Pinecone<br/>hybrid search + rerank)]
    G --> T[Tools<br/>service status, tickets]
    T --> A{User approves?}
    A -->|yes| D[(SQLite tickets)]
    A -->|no| X[No ticket created]
    G --> R{Model router}
    R --> Q[Qwen GGUF<br/>llama.cpp on Vast.ai]
    R --> K[DeepSeek API]
    G -.-> L[LangSmith traces]
```

## Tech stack

| Part | Technology |
|---|---|
| UI | Streamlit |
| Agent | LangGraph |
| Search | Pinecone |
| Models | `unsloth/Qwen4-35B-A3B-GGUF` on Vast.ai, DeepSeek API |
| Tickets and checkpoints | SQLite |
| Tracing and evaluation | LangSmith |
| Tests and linting | pytest, Ruff |

Package versions are pinned in [requirements.txt](requirements.txt).

## Setup

You need Python 3.11. On Windows PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

### API keys

```powershell
Copy-Item .env.example .env
```

Fill in `PINECONE_API_KEY` and `DEEPSEEK_API_KEY` in `.env`. Git ignores this file; never commit it. `LANGSMITH_API_KEY` with `LANGSMITH_TRACING=true` is optional. The other keys can stay empty for now.

## Usage

```powershell
python scripts/ingest.py --upload    # once: load the knowledge base into Pinecone
streamlit run app.py                 # start the chat
```

Questions to try: `How do I fix VPN error 403?`, `Is the VPN down?`, `The printer has no toner, open a ticket`. A question costs about $0.001 (DeepSeek).

## Tests

```powershell
python -m pytest                                  # fakes only: no internet, no keys, free
python -m pytest -m "integration and not paid"    # real Pinecone and models, free (keys in .env)
python -m pytest -m integration                   # the same plus one tiny paid call per model
```

GitHub Actions runs Ruff and the first command for every pull request ([tests.yml](.github/workflows/tests.yml)). It has no keys, so real services are tested only on a developer's computer.

## Results

The final evaluation on the 40 held-out questions is **not done yet**. So far only the development questions were measured; the search was tuned on them, so these numbers are optimistic.

| Metric | Target | Held-out | Development |
|---|---|---|---|
| Recall@5 | ≥ 80% | not measured | 100% on 24 questions ([docs/rerank.md](docs/rerank.md)) |
| Answer correctness | ≥ 80% | not measured | not measured |
| Supported citations | ≥ 90% | not measured | not measured |
| Correct refusals | ≥ 90% | not measured | not measured |
| Ticket safety and user isolation | 100% | not measured | covered by automatic tests |

User stories with the real DeepSeek: 48 of 48 messages passed the automatic check, 16 messages in 3 runs ([docs/user_stories.md](docs/user_stories.md)).

## Data and safety

All documents, users and tickets are synthetic. The project does not connect to real company systems.

## Project documents

- [Smart_desk.md](Smart_desk.md): step-by-step plan (in Russian)
- [PROGRESS.md](PROGRESS.md): current status
- [docs/research_quantization.md](docs/research_quantization.md): research note about quantization and inference
- [docs/benchmark.md](docs/benchmark.md): Qwen Q4, Q5 and partial CPU offload: rules and results (answers not judged yet)
- [docs/deployment.md](docs/deployment.md): how to rent, start and delete the Qwen server
- [CLAUDE.md](CLAUDE.md): rules for working on this project with Claude Code
