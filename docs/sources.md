# Sources and design choices

For each major technology: the section that we used, when it was read, and one choice that we made from it.
All pages below were opened again on **2026-12-30**, so this is the access date of every link. Many of them were first read
earlier, when that part was built; the older dates are in the documents named in the last column.

Claude Code read the pages and wrote this table. The student has not checked it yet.

## Implementation

| Technology, our version | Section used | What it says | Our choice | Where |
|---|---|---|---|---|
| **LangGraph** 1.3.5 | [Graph API, "Conditional edges"](https://docs.langchain.com/oss/python/langgraph/graph-api#conditional-edges) | a routing function reads the state and names the next node | The LLM only names the intent; ordinary functions (`after_classify`, `after_assess`, ...) choose the path. So a model cannot jump to `create_ticket` | [graph.md](graph.md) |
| | [Graph API, "Recursion limit"](https://docs.langchain.com/oss/python/langgraph/graph-api#recursion-limit) | the default is 10,007 steps | We set 20: our longest path has 14 steps, start and end included | `src/config.py` |
| **LangGraph interrupts** | [Interrupts, "Side effects called before interrupt must be idempotent"](https://docs.langchain.com/oss/python/langgraph/interrupts#side-effects-called-before-interrupt-must-be-idempotent) | a node runs again from its start after the pause; put writes after the interrupt, in their own node | `approval` only waits. The write is in a separate node, `create_ticket`, and has a unique key, so a repeated run gives the same ticket | [graph.md](graph.md) |
| **LangGraph SQLite checkpointer** 3.2.0 | [Persistence, "Checkpointer vs. store"](https://docs.langchain.com/oss/python/langgraph/persistence#checkpointer-vs-store) | a checkpointer keeps the state of one thread, a store keeps facts across threads | Only a checkpointer: each chat remembers itself and nothing passes from one user to another | `src/graph/build.py` |
| **LangSmith** 0.18.0 | [Evaluation concepts, "Dataset organization"](https://docs.langchain.com/langsmith/evaluation-concepts#dataset-organization) | separate splits protect against overfitting | Two separate datasets instead of two splits, so an experiment on the development cases cannot touch the held-out ones | [evaluation.md](evaluation.md) |
| | [Mask inputs and outputs, "Rule-based masking"](https://docs.langchain.com/langsmith/mask-inputs-outputs#rule-based-masking-of-inputs-and-outputs) | data can be cleaned before it is sent | Every trace goes through our own `clean()` first | [langsmith.md](langsmith.md) |
| **Pinecone hybrid search**, SDK 11.1.0 | [Hybrid search, "Combine signals"](https://docs.pinecone.io/guides/search/hybrid-search#combine-signals), [RRF, "Fuse in your client"](https://docs.pinecone.io/guides/search/reciprocal-rank-fusion#fuse-in-your-client) | two rankings can be merged by Pinecone or in our own code. For new document indexes Pinecone advises to do it on the server | We merge in our code: our index is a vector index and BM25 runs on our side, which is one of the cases named there. **For a new project we would try the server-side fusion first** | [hybrid_search.md](hybrid_search.md) |
| | [RRF, "Parameters"](https://docs.pinecone.io/guides/search/reciprocal-rank-fusion#parameters) | the default constant is 60 | We keep 60 and tuned only the weights, on development cases | [hybrid_search.md](hybrid_search.md) |
| **Pinecone rerank** | [Rerank results, "Standalone reranking"](https://docs.pinecone.io/guides/search/rerank-results#standalone-reranking) | rerank can be a separate step on any list of texts | Separate step, because the list comes from two searches. If it fails, the hybrid order is used | [rerank.md](rerank.md) |
| **llama-text-embed-v2** | [Model page, "Inputs, limits, and pricing"](https://docs.pinecone.io/models/llama-text-embed-v2) | 2,048 tokens per text, 96 texts per request | Chunks of 500 tokens fit without cutting; uploads go in groups of 96 | `src/config.py` |
| **DeepSeek API**, `deepseek-flash` | [Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing) | thinking is on by default; prices are lower outside peak hours | Thinking is off for short answers. We count the peak price, so our costs are an upper bound | [providers.md](providers.md) |
| | [Error codes](https://api-docs.deepseek.com/quick_start/error_codes) | 402 = no balance, 503 = overloaded | 402 pauses the model at once, because trying again cannot help; 503 may be tried once more | [providers.md](providers.md) |
| | [Create Chat Completion, `stream` and `stream_options`](https://api-docs.deepseek.com/api/create-chat-completion) | the answer can come in pieces; the token usage comes with the last one | Answers are read in pieces, and the price is still counted exactly. An answer that breaks off counts as an error | [graph.md](graph.md) |
| **Qwen4-35B-A3B-GGUF** | [Model card, "Best Practices"](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF#best-practices) | temperature 0.7 without thinking | We use 0 for steady answers. **This goes against the advice** and was not compared with 0.7 | [qwen_model_card.md](qwen_model_card.md) |
| **llama.cpp server** v1.2.0 | [Server README, common and server parameters](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/tools/server/README.md) | `--api-key` protects the server, but `/health` stays public | `/health` only tells us that the model is loaded. The start script also asks once without the key and stops the server if it answers | [deployment.md](deployment.md) |
| **Vast.ai** | [Pricing, "Storage"](https://docs.vast.ai/guides/instances/pricing#storage) | a stopped server still costs money for its disk | We never "stop" a server, only `destroy` it; it also deletes itself after 4 hours | [deployment.md](deployment.md) |
| **Streamlit Community Cloud**, Streamlit 1.68.0 | [Secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) | keys belong in the settings of the app, not in the repository | `.env` on our computer, Streamlit Secrets online | [hosting.md](hosting.md) |
| **Claude Code** | [Best practices, "Give Claude a check to run"](https://code.claude.com/docs/en/best-practices#give-claude-a-check-to-run) | Claude works better with a check that passes or fails | Tests with fakes and Ruff can be run at any time, free and without keys | [ai_use_log.md](ai_use_log.md) |
| **Git** | [Pro Git, "Branching Workflows", topic branches](https://git-scm.com/book/en/v2/Git-Branching-Branching-Workflows) | a short-lived branch for each piece of work | One branch and one pull request per piece of work; `main` is protected | history of the repository |

## Advanced methods

Sources and answers about quantization, GPTQ, AWQ, PagedAttention and FlashAttention are in
[research_quantization.md](research_quantization.md) (read 2026-12-27; only the abstracts of the papers). The choice made from them: the
ready file `UD-Q4_K_M` instead of our own quantization, checked in [benchmark.md](benchmark.md).
