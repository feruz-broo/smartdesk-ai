# Model card notes: `unsloth/Qwen4-35B-A3B-GGUF` (Step 12)

Read on 2026-12-26, before renting a GPU. **Nothing here was measured by us**: these are facts from the sources
at the end. Our own numbers come in Steps 13 and 15.

## What it is

| Fact | Value |
|---|---|
| Base model | `Qwen/Qwen4-35B-A3B`, license Apache 2.0 |
| Type | mixture of experts (MoE): 35B weights, about 3B used per token |
| Extra parts | 20B n-gram table ("engram") and 2B for faster decoding (MTP) |
| Context | up to 1,048,576 tokens; we plan 16k–32k |
| Input | text, images, video; we use text only, so the `mmproj` file is not needed |
| Our pinned revision | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (2026-12-09) |
| Runtime | llama.cpp with [PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626) (merged 2026-12-03) or newer |

## Files we need

Every variant is two files: the model and the n-gram table. The table can stay on the disk
(`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`), so **only the first file must fit in GPU memory**.

| Variant | Download | File 1 (GPU) | File 2 (disk) | Accuracy in Unsloth's test (BF16: 95.3%) |
|---|---|---|---|---|
| UD-Q4_K_M | 35.2 GB | 23.7 GB | 11.5 GB | 94.4% |
| UD-Q5_K_M | 42.4 GB | 27.0 GB | 15.4 GB | 95.2% |

SHA-256, to check after the download:

| File | SHA-256 |
|---|---|
| `UD-Q4_K_M/...-00001-of-00002.gguf` | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| `UD-Q4_K_M/...-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `UD-Q5_K_M/...-00001-of-00002.gguf` | `c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d` |
| `UD-Q5_K_M/...-00002-of-00002.gguf` | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |

## What it changes for us

1. **GPU memory.** Our earlier estimate put the n-gram table on the GPU too. Without it a 32 GB card is enough
   for both variants, by calculation. See the update in [gpu_comparison.md](gpu_comparison.md).
2. **Thinking is on by default.** With our limit of 800 output tokens the model could spend all of them on thoughts and
   return an empty answer. We send `chat_template_kwargs: {"enable_thinking": false}`.
3. **Temperature.** The card advises 0.7, `top_p` 0.8, `top_k` 20 and `presence_penalty` 1.5 without thinking.
   We start with temperature 0 and no penalty, for steady answers and because citations must repeat. This is our
   choice against the card, so Step 13 must check it on the dev cases.
4. **Authentication.** llama-server checks `--api-key` on every path except `/health` and the built-in web page. So our
   health check uses `/v1/models`: it also sees a wrong key and a model that is still loading (503).
5. **One request at a time first (`-np 1`).** [Issue #34920](https://github.com/ggml-org/llama.cpp/issues/34920) reports
   endless `////` with several parallel requests on one build. The author could not repeat it on a fresh server. Still open.
6. **MTP** (`--spec-type draft-mtp`) gives about 1.2–1.3× speed in Unsloth's tests. A candidate for the one
   optimization of Step 15; off at first.

## Sources

- [Model card](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and its Hugging Face API entry (sizes, SHA-256, chat template)
- [Unsloth guide for Qwen4](https://unsloth.ai/docs/models/qwen4) (memory, accuracy, flags)
- [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) and `server-http.cpp` (key check)
