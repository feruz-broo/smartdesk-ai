# Architecture: SmartDesk AI

Step 5 of [Smart_desk.md](../Smart_desk.md). GitHub draws the diagrams below from the Mermaid text.

**Green** = built and checked. **Grey, dashed** = planned; the step number shows when it comes.
The exact graph, exported from the code, is in [graph_diagram.md](graph_diagram.md); its paths are explained in [graph.md](graph.md).

## 1. Target architecture

```mermaid
flowchart TB
    user(["User in a browser"])

    subgraph ui["Streamlit: app.py"]
        chat["Chat UI<br/>history, New chat,<br/>Approve / Reject buttons"]
    end

    subgraph lg["LangGraph: src/graph/"]
        classify["classify<br/>check input, find intent"]
        retrieve["retrieve → assess<br/>enough evidence? max 1 query rewrite"]
        router{"router<br/>rule-based model choice"}
        generate["generate → validate<br/>cite only retrieved chunk IDs"]
        draft["ticket_draft"]
        approval[["approval<br/>interrupt(): wait for the user"]]
        finish["end / recover<br/>answer, sources, metrics, errors"]
    end

    subgraph providers["LLM providers: src/providers/"]
        qwen["Qwen GGUF<br/>llama.cpp on a Vast.ai GPU<br/>API key + HTTPS"]
        deepseek["DeepSeek API<br/>deepseek-flash"]
    end

    subgraph tools["Tools: src/tools/"]
        search["search_knowledge_base"]
        status["lookup_service_status"]
        create["create_ticket<br/>idempotency key: no duplicates"]
        getticket["get_ticket<br/>own tickets only"]
    end

    pinecone[("Pinecone index smartdesk-kb<br/>namespaces dev / test<br/>hybrid search + rerank")]
    statusfile[("data/service_status.json")]
    sqlite[("SQLite<br/>tickets + graph checkpoints")]
    langsmith["LangSmith<br/>traces, secrets redacted"]

    subgraph offline["Offline: scripts/ingest.py"]
        kb["data/kb/*.md<br/>32 synthetic documents"] --> ingest["chunk → hash → embed<br/>llama-text-embed-v2"]
    end

    user <--> chat
    chat <--> classify
    classify -->|"knowledge"| retrieve
    classify -->|"status"| status
    classify -->|"ticket"| draft
    classify -->|"unclear / out of scope"| finish
    classify -->|"my ticket?"| getticket
    retrieve --> search
    search --> pinecone
    status --> statusfile
    retrieve --> router
    router --> generate
    generate <-->|"chosen model"| qwen
    generate <-->|"chosen model"| deepseek
    qwen -.->|"error or timeout: 1 fallback"| deepseek
    generate --> finish
    draft --> approval
    approval -->|"approved, once"| create
    approval -->|"rejected"| finish
    create --> sqlite
    getticket --> sqlite
    approval -.->|"checkpoint: state saved while waiting"| sqlite
    finish -.->|"trace of the whole run"| langsmith
    ingest --> pinecone

    classDef done fill:#d4edda,stroke:#2e7d32,color:#1b4d20
    classDef planned fill:#f2f2f2,stroke:#888,stroke-dasharray:5 4,color:#444
    class router,chat,search,pinecone,deepseek,kb,ingest,classify,retrieve,generate,draft,approval,finish,status,create,getticket,statusfile,sqlite,langsmith done
    class qwen planned
```

Notes:
- The graph saves a checkpoint to SQLite after every node (memory between turns); LangSmith traces every node. Only one arrow of each is drawn to keep the picture readable.
- The router rules work (Step 14, [router.md](router.md)). Qwen takes part when `QWEN_BASE_URL` is set; no real server was used yet.
- Pinecone is green: dense search, hybrid search (BM25 runs locally) and rerank work.
- The router picks a model **before** generation; the fallback switches model **after** an error. At most 1 fallback per turn. The picture shows it for the answer; the small jobs (intent, rewrite, draft) have the same fallback.

## 2. The simple path (Step 4, before LangGraph)

One straight path, each question answered on its own. The chat now uses the graph; only `scripts/ask.py` still works this way.

```mermaid
flowchart LR
    user(["User"]) --> app["scripts/ask.py"]
    app --> answer["src/answer.py<br/>prompt + citation check"]
    answer --> search["search_knowledge_base<br/>top 5 chunks"]
    search --> pinecone[("Pinecone<br/>namespace dev, 33 chunks")]
    answer --> deepseek["DeepSeek API<br/>deepseek-flash"]
    answer --> app

    classDef done fill:#d4edda,stroke:#2e7d32,color:#1b4d20
    class app,answer,search,pinecone,deepseek done
```

## 3. Ticket with approval (Step 8–9)

The approval rule is enforced by code, not by the LLM: `create_ticket` can only run after the graph resumes with "approve".

```mermaid
sequenceDiagram
    actor U as User
    participant S as Streamlit
    participant G as LangGraph
    participant DB as SQLite

    U->>S: "Create a ticket: VPN still fails"
    S->>G: run(thread_id, message)
    G->>G: classify → ticket_draft
    G-->>S: interrupt(): draft for approval
    S-->>U: shows draft + Approve / Reject
    alt Approve
        U->>S: Approve
        S->>G: resume("approve")
        G->>DB: create_ticket(..., idempotency_key)
        DB-->>G: ticket ID (same key again = same ticket, no duplicate)
        G-->>S: "Ticket T-… created"
    else Reject
        U->>S: Reject
        S->>G: resume("reject")
        G-->>S: "No ticket created"
    end
```

## 4. Components

| Component | Role | Where | Status |
|---|---|---|---|
| Streamlit | chat UI only, no business logic; password and usage limits for the online demo ([hosting.md](hosting.md)) | `app.py`, `src/chat.py`, `src/access.py`, `src/limits.py` | ready for hosting (Step 18), not online yet |
| LangGraph | state, nodes, conditional edges, memory, approval | `src/graph/` | done (Step 8) |
| Router | rule-based model choice, 1 fallback, pause after errors | `src/router.py`, `src/privacy.py`, `src/graph/nodes.py` | done with fake Qwen (Step 14, [router.md](router.md)) |
| Qwen | self-hosted model, llama.cpp on Vast.ai, API key + HTTPS | `deploy/` ([deployment.md](deployment.md)) | scripts ready (Step 12), not rented yet (Step 13) |
| DeepSeek | hosted LLM, `deepseek-flash` | `src/providers/deepseek.py` | common interface done (Step 10a, `docs/providers.md`) |
| Pinecone | vector index, namespaces `dev` / `test` | `src/retrieval/` | dense, hybrid and rerank done (Steps 3, 6, 7) |
| Tools | `search_knowledge_base`, `lookup_service_status`, `create_ticket`, `get_ticket` | `src/tools/` | done (Steps 3c, 8) |
| SQLite | tickets and graph checkpoints | `data/*.db`, not in Git | done (Step 8) |
| LangSmith | traces of every run, secrets redacted ([langsmith.md](langsmith.md)) | `src/tracing.py` | done (Step 17) |
| Ingestion | chunk, hash, embed, sync | `scripts/ingest.py`, `src/retrieval/` | done (Steps 2–3b) |

## 5. Limits per user turn (from CLAUDE.md)

1 query rewrite, 1 provider fallback, 2 read-tool calls, 1 approved write; a timeout on every external call; 3–6 chunks sent to the LLM.
