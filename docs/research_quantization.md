# Research note: quantization and inference (Step 16)

Written 2026-12-27 from the sources at the end. **Written before our first run of Qwen**; our measurements are in
[benchmark.md](benchmark.md). Every number is marked:
**[source]** published by others, **[file]** read from the header of the real model file, **[calc]** our arithmetic,
**[ours]** measured in this project. Our own benchmark is Step 15.

## Short version

- Quantization stores the same trained weights with fewer bits. Fine-tuning changes what the model knows. They are different things.
- Our model needs 71.8 GB for its main weights in BF16 and 23.7 GB as `UD-Q4_K_M` [file]. It then fits a 32 GB or 48 GB card.
- "3B active" makes the model fast, not small: all 35B weights must be stored.
- The plan for Step 15: start with `UD-Q4_K_M`, compare with `UD-Q5_K_M`, keep the cheaper one that passes our own questions.
- For a small helpdesk the DeepSeek API is far cheaper than any rented GPU. We run Qwen to learn and compare, not to save money.

## 1. Numerical precision

| Format | Bits per weight | How a number is stored | Typical use |
|---|---|---|---|
| FP32 | 32 | 1 sign, 8 exponent, 23 mantissa bits | training, a few sensitive tensors |
| FP16 | 16 | 1 / 5 / 10: finer steps, but the largest value is 65,504 | inference |
| BF16 | 16 | 1 / 8 / 7: range of FP32, coarser steps | training and inference; Qwen4 is published in it |
| INT8 | 8 | 256 whole numbers and a scale | small loss |
| INT4 | 4 | 16 whole numbers and a scale | large saving, needs care |

Integers need a **scale** `S`: `q = round(x / S) + Z`, and back `x ≈ S · (q − Z)`. The difference is the rounding error.
One scale for a whole tensor is bad: one large weight makes the steps coarse for all the others. So low-bit methods use
one scale for each small group of weights. The scales take space too, which is why "4-bit" files use more than 4 bits.

## 2. What is quantized, and when

**Weights only or also activations.** Activations are the temporary numbers that appear while the model works.

| | Weight-only (GGUF, GPTQ, AWQ) | Weights and activations (for example W8A8) |
|---|---|---|
| Stored in low precision | weights | weights and activations |
| Calculation | weights are unpacked to higher precision first | directly in low precision; the GPU must support it |
| Helps most when | reading memory is the limit: one chat, token by token | calculation is the limit: long prompts, large batches |

**After or during training.**

| | PTQ: after training | QAT: during training |
|---|---|---|
| How | round a finished model | the model trains with simulated rounding and learns to tolerate it |
| Needs | minutes to hours, little or no data | training data and many GPU hours |
| Quality | good at 8 bits, usually good at 4 | usually the best at very low bits |

Our file is PTQ. QAT for a 35B model is far outside our budget.

**Calibration** runs a small text sample through the model to see which weights matter, so that rounding hurts them less.
It does not train the model. In llama.cpp the result is an importance matrix (imatrix). Our file names its own: 632 entries from
93 pieces of an Unsloth text [file]. If the sample is unlike the real questions, the protection may be misplaced.

**Quality loss** is measured in three ways: how much the output probabilities move (KL divergence, perplexity), public tests, and
the real task. Only the last one decides for us.

## 3. GGUF, K-quants, GPTQ and AWQ

**GGUF is a file format, not a quantization method.** One file holds the weights, the tokenizer data and the settings, and it can be
opened with `mmap`, so parts can stay on the disk. A GGUF file may contain BF16, Q8_0, K-quants and other types at once.

**K-quants** are weight types inside GGUF. They work on super-blocks of 256 weights with two levels of scales:

| Type | Blocks in 256 weights | Real bits per weight |
|---|---|---|
| Q4_K | 8 × 32 | 4.5 |
| Q5_K | 8 × 32 | 5.5 |
| Q6_K | 16 × 16 | 6.5625 |

`Q4_K_M` is a recipe: mostly Q4_K, with more bits for sensitive tensors. "UD" is Unsloth's own recipe that chooses types layer by layer.

| | GGUF K-quants | GPTQ | AWQ |
|---|---|---|---|
| Main idea | two-level scales, mixed types per tensor | rounds step by step and corrects the remaining weights for the error already made (second-order information) | finds the few weight channels with the largest activations and scales them up before rounding |
| Calibration text | optional (imatrix) | required | required |
| Usual group | 32 or 16 inside 256 | 128 | 128 |
| Usual program | llama.cpp | GPU servers such as vLLM | GPU servers such as vLLM |
| Part of the model on CPU or disk | yes, a normal feature | not the usual way | not the usual way |
| Published claim | – | 175B model in about 4 GPU hours, 3–4 bits, very small loss | protecting 1% of the weights greatly reduces the error |

All three are PTQ and weight-only. The published claims come from different models, so they do not show which method is best for Qwen4.
**We use GGUF** because the assignment names this checkpoint and because llama.cpp can leave the n-gram table on the disk.

## 4. What is inside our Qwen file

We downloaded the first 30 MB of each file at our pinned revision `3260a77` and read the list of tensors. The sizes calculated from
this list, 23.65 and 27.01 GB, agree with the real files, 23.66 and 27.02 GB.

| | UD-Q4_K_M | UD-Q5_K_M |
|---|---|---|
| Main file: 35.9B weights | 23.7 GB | 27.0 GB |
| Average bits per weight [calc] | **5.27** | **6.02** |
| Experts, 33.0B weights (92%) | mostly Q4_K and Q5_K, some IQ4_XS and Q6_K | Q5_K and Q6_K |
| Attention and output layer | mostly Q8_0 | Q8_0 and Q6_K |
| Expert router (chooses the experts) | F32 | F32 |
| Second file: n-gram table, 20.5B weights, can stay on disk | 11.5 GB, IQ4_NL | 15.4 GB, Q5_1 |

**So "4-bit" is really 5.27 bits.** The estimate 35B × 4 / 8 = 17.5 GB is about 6 GB too low even without the n-gram table.

**Mixture of experts.** Each layer has 256 experts and uses 8 for a token. That is about 1.0B of 32.2B expert weights, plus about 2.3B
weights that always work (lookup tables not counted): **about 3.3B active** [calc]. The next token may need other experts, so all of them must be ready in memory.
Active weights decide the speed; total weights decide the memory.

**What Unsloth measured** (speed on one NVIDIA B200; accuracy on 300 questions, 4 answers each) [source]:

| Variant | Main file | Accuracy | KL divergence | Tokens per second |
|---|---|---|---|---|
| UD-IQ1_S | 9.8 GB | 89.6% | 0.3008 | 168.2 |
| UD-IQ2_M | 15.1 GB | 94.3% | 0.1084 | 156.9 |
| **UD-Q4_K_M** | 23.7 GB | 94.4% | 0.0387 | 169.7 |
| **UD-Q5_K_M** | 27.0 GB | 95.2% | 0.0292 | 169.1 |
| UD-Q8_K_XL | 40.5 GB | 94.8% | 0.0171 | 152.5 |
| BF16 | 71.8 GB | 95.3% | 0 | not given |

Two lessons. KL divergence falls steadily, but accuracy does not: Q8 scores below Q5. So differences below one point are probably
noise with 300 questions, and **Q5 is not proven better than Q4 in this test**. And fewer bits are not always faster: 2-bit is slower than 4-bit here.

## 5. The five questions

### 1. Why can a lower-bit model fit a cheaper GPU yet be slower or less accurate?

**It fits** because the weights take less space. **It can be less accurate** because each weight is rounded more; the loss grows quickly below
about 3 bits (table above). **It can be slower** for three reasons:

- The cheaper GPU itself may have slower memory. In our list of offers the 48 GB RTX 8000 reads 522 GB/s and the A100 1,671 GB/s.
- Weights must be unpacked before the calculation, and complicated low-bit types cost more work.
- If the model still does not fit, some layers run on the CPU, which is slower: in Unsloth's
  test with 24 GB, 69–72 tokens per second, or 131–138 with a special expert cache on the GPU.

A less accurate model can also cost more per solved question: wrong answers lead to repeated questions and tickets.

### 2. What uses GPU memory, and what does each part depend on?

| Part | Grows with | For us, Q4, 16k context, one request |
|---|---|---|
| Weights | number of weights × bits; **not** with context | 22.0 GiB [file] |
| KV cache | context × parallel requests × cache precision; **not** with weight bits | 0.31 GiB [calc] |
| State of the linear-attention layers | parallel requests; **not** with context | about 0.06 GiB [calc] |
| Runtime buffers | batch size, backend, some settings | 1–2 GiB, a guess |
| **Total** | | **about 24 GiB; measured 2026-12-29: 22.0 GiB** [ours] |

The KV cache keeps the keys and values of earlier tokens, so that they are not calculated again. It is unusually small here: only 10 of 40
layers use full attention, so a token takes 20 KiB. At the maximum context of about 1 million tokens it would still be 20 GiB, almost
as much as the weights. **For our short chats, shrinking the context or the KV precision saves less than 0.3 GiB**; weight bits matter much more.

### 3. When does batching help, and how do the two kinds of caching differ?

**Batching.** Reading the weights is the slow part, and one reading can serve many requests. So the total number of tokens per second grows.
But each user shares the GPU, and with simple batching a short answer waits for the longest one. **Continuous batching** lets requests join
and leave after every token, which removes most of this waiting. A long new prompt can still slow down the others, and every parallel
request needs its own KV cache. Batching helps when many people ask at once. For one person in a chat it brings nothing, and we start with one request
at a time (`-np 1`).

| | Prefix cache | Application cache |
|---|---|---|
| Keeps | the model's work on the **same beginning** of a prompt | a **finished result**: search results or an answer |
| Works when | the first tokens are identical | the whole key is identical, for example question + corpus version |
| Saves | reading the prompt; the answer is still generated | the whole call |
| Risk | cache shared between users needs isolation | old or private data shown to the wrong person |
| In our project | DeepSeek does it itself: $0.006 instead of $0.30 per 1M input tokens. llama.cpp has it on by default | the answer to an identical first question of a chat is kept for an hour (`src/router.py`); a search cache is not built |

To use the prefix cache, the fixed instructions must stand first and the changing part (chunks, question) last. We have not measured our hit
rate. With hybrid models such as Qwen4, llama.cpp can reuse a changed prompt only from saved checkpoints, so the gain may be smaller.

### 4. How do hybrid search and reranking reduce cost, and when do they increase it?

They put the right text into fewer chunks. Exact-word search finds codes such as `VPN-403`; the reranker reads 20 candidates and only 5 go to
the model. Fewer input tokens are cheaper, and less unrelated text means fewer mistakes and repeated questions.

**With our prices the token saving alone does not pay for a paid reranker** [calc]:

- A chunk has 277 tokens on average. Sending 5 instead of 20 saves about 4,160 tokens, or **$0.0012** at the DeepSeek peak price.
- One paid rerank request costs **$0.002** (Pinecone Standard). It pays off only above about 6,700 saved tokens.
- Today we pay nothing, because we stay within 500 free requests a month.

They also increase cost when a query rewrite adds a model call and a second search, when dense search was already right, and in waiting time:
one rerank took 0.78 s [ours]. In our small knowledge base dense search already found every needed chunk on 24 dev questions
(Recall@5 = 1.000), so reranking **has not shown a clear benefit yet** [ours, `docs/rerank.md`]. It should matter more with more documents.

### 5. When is an always-on GPU cheaper than an API?

The API is paid per question, the GPU per hour, also when nobody asks. With an RTX A6000 at $0.428 an hour and about $0.00042 per question
with DeepSeek (preliminary, peak price):

| Questions a month | DeepSeek API | GPU always on | GPU 8 h × 22 days + API |
|---|---|---|---|
| 100 | $0.04 | $312 | $75 |
| 1,000 | $0.42 | $312 | $75 |
| 10,000 | $4.20 | $312 | $76 |

Break-even [calc]: about **744,000 questions a month** for the always-on GPU, or 224,000 with office hours. In other words, **one question every
3.5 seconds for every paid hour**. Our server with one request at a time may not even be that fast. Switching the GPU off at night lowers the bill
but not this required pace: only utilization decides. A GPU can still be right for other reasons: private data, no dependence
on a provider, stable prices.

## 6. Other optimizations

| Topic | What it does | Trade-off | Where |
|---|---|---|---|
| FlashAttention | the same exact attention with fewer trips between slow and fast GPU memory | no quality loss; the GPU must support it | llama.cpp `-fa` (default: auto), vLLM |
| PagedAttention | stores the KV cache in small pages, so little memory is wasted and pages can be shared; 2–4× throughput in the paper | helps with many parallel users, not with one chat | vLLM; llama.cpp has its own shared KV cache instead |
| Speculative decoding | a small model or extra head guesses several tokens, the big model checks them together; 2–3× in the paper, 1.2–1.3× for Qwen4 (Unsloth) | same results in theory; extra memory; wrong guesses waste work, worst on a busy server | llama.cpp `--spec-type draft-mtp`, vLLM |

**These change the model itself, quantization does not:**

| Method | What changes | Gain | Possible loss |
|---|---|---|---|
| Quantization | bits per weight; the structure stays | memory, often speed | rounding error |
| Pruning | weights or layers are removed | fewer weights | knowledge; scattered zeros give no speed without special support |
| Distillation | a new small model learns from a large one | much smaller and faster | needs training; loses rare skills |
| MoE | architecture: many experts, few used per token | speed of a small model with the knowledge of a large one | memory stays large |

## 7. What we decided

1. **First variant: `UD-Q4_K_M`**, second `UD-Q5_K_M`, on the same card with 32 GB or more. Q4 stays unless Q5 is clearly better on our questions.
2. **Not below 4 bits.** It would allow a cheaper card, but the KL divergence is almost three times higher at 2 bits.
3. **Suggested optimization for Step 15: moving experts to the CPU (`--n-cpu-moe`)**. It shows directly what a smaller, cheaper card costs in speed.
   FlashAttention on/off is the simple reserve. Context length and KV precision are poor choices here: they can save less than 0.3 GiB.
4. **DeepSeek remains the economical choice** for our traffic; Qwen is the self-hosted comparison and reserve.

**Result, 2026-12-29: Q4 stays**, Q5 was not better on our 11 judged answers ([benchmark.md](benchmark.md)).

**Measured in Step 15:** real GPU memory, time to first token, tokens per second, p50/p95, quality on our questions, valid JSON,
cold start. If the measurements disagree with this note, the note will be corrected.

## Sources (read 2026-12-27)

- Model: [GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [base model `config.json`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json), [Unsloth guide and measurements](https://unsloth.ai/docs/models/qwen4)
- llama.cpp: [quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md), [imatrix](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md), [server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [K-quant blocks in `ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h); [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- Hugging Face: [quantization overview](https://huggingface.co/docs/transformers/quantization/overview), [concepts](https://huggingface.co/docs/transformers/quantization/concept_guide)
- vLLM: [quantization](https://docs.vllm.ai/en/latest/features/quantization/), [prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/); DeepSeek: [prices](https://api-docs.deepseek.com/quick_start/pricing), [context caching](https://api-docs.deepseek.com/guides/kv_cache)
- Papers (abstracts only): [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978), [PagedAttention](https://arxiv.org/abs/2309.06180), [FlashAttention](https://arxiv.org/abs/2205.14135), [speculative decoding](https://arxiv.org/abs/2211.17192), [distillation](https://arxiv.org/abs/1503.02531), [SparseGPT (pruning)](https://arxiv.org/abs/2301.00774), [PTQ and QAT white paper](https://arxiv.org/abs/2106.08295)
- Ours: [gpu_comparison.md](gpu_comparison.md), [qwen_model_card.md](qwen_model_card.md), [rerank.md](rerank.md), [chunking_comparison.md](chunking_comparison.md), `scripts/forecast_costs.py`
