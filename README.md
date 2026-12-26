# SmartDesk AI

[![tests](https://github.com/feruz-broo/smartdesk-ai/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/feruz-broo/smartdesk-ai/actions/workflows/tests.yml)

An IT support assistant for a fictional small company. It answers questions about VPN, Wi-Fi, email, printers, passwords and software setup from a trusted knowledge base, cites its sources, and creates a support ticket only after the user approves it.

> **Status: planning.** The application code is not written yet. See [PROGRESS.md](PROGRESS.md) for what is done. Sections marked *planned* describe the target design.

## Features (planned)

- **Cited answers:** hybrid search (meaning + exact keywords) with reranking, so error codes such as `VPN-403` are found
- **Honest refusals:** says so when the knowledge base has no answer
- **Two models:** self-hosted Qwen and the DeepSeek API, with routing and one fallback if a provider fails
- **Safe tickets:** draft, then approve or reject, then exactly one ticket
- **Measured cost and quality:** 50 labeled test scenarios and a cost ledger

## Architecture (planned)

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

### API keys (planned)

The app will need keys for Pinecone, DeepSeek, LangSmith and the Qwen server. They go in a local `.env` file, which Git ignores. A `.env.example` template will list the variable names.

## Usage (planned)

These commands will work once the matching code exists:

```powershell
python scripts/ingest.py    # load the knowledge base into Pinecone
streamlit run app.py        # start the chat
python -m pytest            # run the tests
```

## Tests

```powershell
python -m pytest                                  # fakes only: no internet, no keys, free
python -m pytest -m "integration and not paid"    # real Pinecone and models, free (keys in .env)
python -m pytest -m integration                   # the same plus one tiny paid call per model
```

GitHub Actions runs Ruff and the first command for every pull request ([tests.yml](.github/workflows/tests.yml)). It has no keys, so real services are tested only on a developer's computer.

## Results

No measurements yet. Targets from the assignment:

| Metric | Target | Measured |
|---|---|---|
| Recall@5 | ≥ 80% | not measured |
| Answer correctness | ≥ 80% | not measured |
| Supported citations | ≥ 90% | not measured |
| Correct refusals | ≥ 90% | not measured |
| Ticket safety and user isolation | 100% | not measured |

## Data and safety

All documents, users and tickets are synthetic. The project does not connect to real company systems.

## Project documents

- [Smart_desk.md](Smart_desk.md): step-by-step plan (in Russian)
- [PROGRESS.md](PROGRESS.md): current status
- [docs/deployment.md](docs/deployment.md): how to rent, start and delete the Qwen server
- [CLAUDE.md](CLAUDE.md): rules for working on this project with Claude Code
