# GPU choice for Qwen on Vast.ai

Step 5b of [Smart_desk.md](../Smart_desk.md). Nothing was rented: offers are from the public Vast.ai search,
fetched 2026-12-25 07:04 UTC with `python scripts/vast_offers.py --csv docs/gpu_offers_snapshot.csv`
(raw rows in [gpu_offers_snapshot.csv](gpu_offers_snapshot.csv)). Offers change within minutes: one card in this list
was rented between two runs one minute apart. So this document fixes the **GPU class and the selection rules**;
the exact machine is chosen at rental time (Step 13) by re-running the script.

> **Update 2026-12-26 (Step 12, [qwen_model_card.md](qwen_model_card.md)): the memory estimate below is too high.**
> The second file of each variant is an n-gram table that llama.cpp can read from the disk. Only the first file must
> be on the GPU: 23.7 GB (22.0 GiB) for Q4_K_M, 27.0 GB (25.2 GiB) for Q5_K_M. With a 32k context and buffers that is
> about **25 GiB and 28 GiB**, a calculation, not a measurement.
>
> - **24 GB** is still too small for Q4_K_M fully on the GPU (UD-IQ4_XS, 20.5 GB, would fit).
> - **32 GB** fits both variants by calculation, with little room to spare for Q5_K_M.
> - **48 GB** stays the safe choice.
>
> **Second correction (Step 12c): the RTX 8000 chosen below cannot run our server.** The pinned llama.cpp image needs a
> driver with CUDA 12.8 or newer, and the RTX 8000 offers had 12.6. `scripts/vast_offers.py` now hides such machines.
> Offers that fit, 2026-12-26 12:39 UTC, real price with 100 GB disk:
>
> | Card | Memory | Price per hour | 16 hours | Note |
> |---|---|---|---|---|
> | Tesla V100 | 32 GB | $0.188–0.341 | $3.0–5.5 | from 2017; llama.cpp still builds for it, not tried by us |
> | RTX 5000 Ada, RTX 4080S, RTX PRO 4500 | 32 GB | $0.393–0.454 | $6.3–7.3 | modern |
> | **RTX A6000** | **48 GB** | **$0.428–0.589** | **$6.8–9.4** | **first choice** |
>
> Each new rental downloads the model again: $0.05–3 for both variants, depending on the machine. Realistic total for
> 16 hours on an A6000: **about $7–11** (estimate). The text below is the original analysis from 2026-12-25.

## 1. How much memory the model needs

**Correction to the plan.** The plan says "~17.5 GB weights at Q4, so ~24 GB VRAM". That is 35B parameters × 4 bits.
The real files are about twice as large:

| GGUF file (`unsloth/Qwen4-35B-A3B-GGUF`) | Size | Fits fully in |
|---|---|---|
| UD-IQ2_M (smallest useful) | 26.6 GB (24.8 GiB) | 32 GB card |
| UD-IQ3_S | 29.8 GB (27.8 GiB) | 32 GB card |
| **UD-Q4_K_M** (main variant) | **35.2 GB (32.8 GiB)** | **48 GB card** |
| UD-Q5_K_M (more accurate variant for Step 15) | 42.4 GB (39.5 GiB) | 48 GB card |
| UD-Q6_K | 51.0 GB (47.5 GiB) | 80 GB card |

Source: Hugging Face API (`/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main/<variant>`), repository revision
`3260a77`, read 2026-12-25. Why larger than 17.5 GB: "UD" quants keep important tensors at higher precision, and the
GGUF metadata reports 56.4B parameters in total (the model has extra modules besides the 35B main weights).
The vision file (`mmproj`, 0.9 GB) is not needed: we only send text.

**KV cache** (from `Qwen/Qwen4-35B-A3B` `config.json`): only 10 of 40 layers use full attention, with 2 KV heads × 256 dims.
In f16 that is 2 (K, V) × 10 × 2 × 256 × 2 bytes = **20 KiB per token**:

| Context | KV cache |
|---|---|
| 8k tokens | 0.16 GiB |
| 32k tokens | 0.63 GiB |

The other 30 layers use linear attention with a fixed state of about 60 MiB per sequence (30 × 32 heads × 128 × 128 × 4 bytes).
The config has more modules (indexer, n-gram embeddings, MTP) whose memory is not counted here.

**Total for UD-Q4_K_M with a 32k context:** 32.8 (weights) + 0.6 (KV) + 0.1 (linear state) + about 1–2 GiB
(compute buffers, CUDA context; estimate) ≈ **35 GiB**. So a **48 GB card** is needed to keep the whole model on the GPU,
and it also fits Q5_K_M (≈ 42 GiB) for the quantization benchmark on the same hardware (Step 15 requires that).
All of this is an estimate: Step 13 measures it with `nvidia-smi`.

**24 GB is still possible, but slower:** llama.cpp can keep the MoE expert weights of some layers in CPU RAM
(`-ncmoe, --n-cpu-moe N`: "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU", server README).
About 10 GiB would move to CPU RAM, so the machine needs plenty of RAM, and generation gets slower.

## 2. How Vast.ai charges (docs.vast.ai, read 2026-12-25)

- **GPU time:** "Billed by the second for actual usage"; no minimum rental time is stated. Not charged while "Loading".
- **Disk:** charged while the instance exists, also when stopped: "Stopping an instance does not avoid storage costs".
  **Delete the instance** to stop paying.
- **Traffic:** "charged bandwidth prices for every byte sent or received". The model download alone is 78 GB (Q4 + Q5).
- **Credits first:** "You must add credits to your account before starting any instances". At $0 instances stop and data is scheduled for deletion.
- **On-demand vs interruptible:** interruptible is often 50%+ cheaper but "May be paused if outbid". We use **on-demand**:
  a paused server in the middle of a benchmark or the demo would waste more than it saves.

The price shown in the search (`dph_total`) includes only about 8 GB of disk. **Real price** below = GPU price +
100 GB disk (Q4 + Q5 files + system). The difference matters: one RTX 3090 costs $0.156/h in the search but $0.267/h for real,
because its disk is expensive.

## 3. Compared offers

Filters: verified host, reliability ≥ 98%, 1 GPU, on-demand, disk ≥ 100 GB, download ≥ 300 Mb/s, RAM ≥ 30 GB.

| | RTX 3090 | Tesla V100 | **Quadro RTX 8000** | RTX A6000 | A100 PCIe |
|---|---|---|---|---|---|
| Offer ID | 65382268 | 66313996 | **55692149** | 45242185 | 58146224 |
| VRAM | 24 GB | 32 GB | **48 GB** | 48 GB | 80 GB |
| Real price, $/h | 0.267 | 0.188 | **0.296** | 0.456 | 0.894 |
| Price in search, $/h | 0.156 | 0.162 | 0.244 | 0.404 | 0.869 |
| Download 78 GB, one time | $1.21 | $0.34 | **$0.20** | $2.02 | $0.20 |
| Reliability | 99.04% | 99.48% | **99.66%** | 99.85% | 99.73% |
| Memory bandwidth | 805 GB/s | 780 GB/s | 522 GB/s | 685 GB/s | 1671 GB/s |
| Disk | ≥ 100 GB | ≥ 100 GB | ≥ 100 GB | ≥ 100 GB | ≥ 100 GB |
| Internet down | 434 Mb/s | 772 Mb/s | 549 Mb/s | 8203 Mb/s | 728 Mb/s |
| CPU RAM | 36 GB | 39 GB | 79 GB | 47 GB | 126 GB |
| Max rental | 371 days | 23 days | 94 days | 24 days | 90 days |
| Min rental | none (per second) | none | none | none | none |
| Location | California | Utah | California | Delaware | Michigan |
| Q4_K_M fully on GPU | no: experts partly on CPU, slower | no: IQ3 only, or partial CPU | **yes** | yes | yes |
| Q5_K_M for Step 15 | no | no | **yes** | yes | yes |
| Notes | 36 GB RAM is tight for CPU offload | oldest architecture (2017) | older architecture (Turing); slower memory than A6000 | newer (Ampere); expensive traffic | everything fits, even Q6; 3× the price |

Memory bandwidth matters because generation speed is limited mostly by how fast the GPU reads the weights.
With MoE only about 3B parameters are read per token, so even 522 GB/s should be enough for a chat; Step 15 measures the real tokens/s.

## 4. Decision

**Class: one 48 GB GPU, on-demand. First choice: the cheapest 48 GB offer by real price (here Quadro RTX 8000, $0.296/h);
if it is gone, RTX A6000.**

Why:
- 48 GB is the smallest class that runs Q4_K_M **and** Q5_K_M fully on the GPU, so Step 15 compares quants on the same hardware.
- A 48 GB card costs about the same as a 24 GB RTX 3090 ($0.296 vs $0.267/h), and the 3090 would need slow CPU offload.
- 80 GB (A100) is not needed for our model and costs 3× more.

Rules when renting in Step 13 (re-run `python scripts/vast_offers.py --vram 48`):
1. Verified host, reliability ≥ 99%, on-demand, disk ≥ 100 GB.
2. Compare by **real price + download cost**, not by the search price.
3. Max rental ≥ 7 days, download ≥ 300 Mb/s, CPU RAM ≥ 32 GB, CUDA driver new enough for the pinned llama.cpp build.
4. Before the benchmark, check that llama.cpp runs with flash attention on that GPU (older Turing cards may need `-fa off`).

## 5. Expected GPU cost (estimate, not spent)

| Work | Hours |
|---|---|
| Step 13: set up llama.cpp, download, first run, teardown test | 3 |
| Step 15: quantization benchmark (2 variants × 20 prompts + cold start) | 4 |
| Step 20: routing and reliability experiments | 4 |
| Demo and recording | 2 |
| Reserve for problems | 3 |
| **Total** | **≈ 16 hours** |

At $0.30–0.46/h: **≈ $5–7.5** GPU time + $0.2–2 download, so **about $5–10** of the $25 budget.
Delete the instance after each session: a stopped instance still pays for its disk.
