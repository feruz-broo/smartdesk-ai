# Benchmark of Qwen variants (Step 15)

**Status, 2026-12-29: done. All three setups were measured on one rented card and judged. Choice: `UD-Q4_K_M`, fully on the GPU.**
The rules below were written before the first run. All numbers: `evals/quant_benchmark.csv`, raw data: `evals/results/bench_*.json`.

## Results, 2026-12-29

Quadro RTX 8000 48 GB, $0.281 per hour, llama.cpp v1.2.0 CUDA, 60 requests per setup.

| | `q4` | `q5` | `q4-cpu10` |
|---|---|---|---|
| File, GB | 35.18 | 42.38 | 35.18 |
| Peak GPU memory, GiB | 22.0 | 25.0 | 17.8 |
| Peak RAM, GB (without the mapped file) | 23.6 (4.6) | 26.9 (4.5) | 32.8 (4.6) |
| Time to first token p50 / p95, s | 1.6 / 2.1 | 1.7 / 2.2 | 5.5 / 7.6 |
| Whole answer p50 / p95, s | 2.5 / 6.4 | 2.5 / 6.9 | 7.4 / 13.6 |
| Tokens per second | 78 | 80 | 49 |
| First request of a new process, s | 7.7 | 8.1 | 15.8 |
| Valid JSON | 100% | 100% | 100% |
| Right by code (9 prompts) | 8 | 7 | 7 |
| Answers with a valid citation / invented citations | 100% / 0 | 100% / 0 | 100% / 0 |
| Answers right (11, by the judge) | 10 (91%) | 10 (91%) | 10 (91%) |
| Answers supported by their sources | 100% | 100% | 100% |

- **Q5 is not slower than Q4**, it only needs 3 GiB more GPU memory. Q4 is ahead by one prompt, which can be chance.
- **Moving the experts of 10 layers to the normal memory** saves 4.3 GiB and makes a whole answer about 3 times slower. It still stays
  below the limit of 30 s.
- All mistakes are the ticket categories of B19 and B20, also seen in the rehearsal. Both can be argued; the expected answers were not changed.
- Every setup gave the same text in all three rounds, so three rounds measure speed, not quality: quality rests on 20 answers.
- Q4 peaked at 22.0 GiB, less than the 25 GiB we planned with. A 24 GB card could be enough. Not tried.
- **Cold start:** the 7.7 s above are with the model file already in the memory of the machine. Right after the download, loading took 107 s and
  the first two answers did not come within the 30 s of the bot. These were seen by chance, not measured by the program. `start` now asks
  one question itself, so that the user does not wait.

## What is compared

| Setup | Variant | One change | Question |
|---|---|---|---|
| `q4` | UD-Q4_K_M | – | the main choice |
| `q5` | UD-Q5_K_M | more bits per weight | is it better on our questions, and what does it cost? |
| `q4-cpu10` | UD-Q4_K_M | experts of the first 10 layers in the normal memory (`--n-cpu-moe 10`) | about 5 GB less GPU memory [calculated]: how slow would a cheaper 24 GB card be? |

All three run on the same rented card, one after another, with the same context (16,384 tokens), one request at a time, temperature 0 and
thinking off: the settings of the bot.

## The 20 prompts

`evals/bench_prompts.yaml`, built only from the 30 dev cases: 12 questions with sources (one of them has no answer in the sources), 5
messages to sort, 3 ticket drafts. The bot's own functions make the prompts. The sources are written in the file, so every setup reads the
same text, and no search or rerank request is needed.

## How it is measured

1. The server process starts. **Cold:** loading time and the first request, reported separately.
2. One warm-up request, not counted.
3. **Warm:** the 20 prompts three times, 60 requests. The prompt cache is off, otherwise rounds 2 and 3 would skip most of the reading.

| Number | Where it comes from |
|---|---|
| File size | Hugging Face, checked by SHA-256 |
| Peak GPU memory | `nvidia-smi` twice a second |
| RAM | peak of the server process. The model file is mapped into memory, so this includes parts of the file; `ram_own_gb` is without them |
| Time to first token, whole answer p50/p95 | on our computer, so the network is included; its round trip is measured too |
| Tokens per second, prompt time | reported by llama-server, without the network |
| JSON success | the reply can be read and fits the schema. The bot asks for JSON only in words, so the model can fail |
| Right (by code) | intent, ticket category, and "not found" for the question without an answer |
| Citations | answers with at least one valid citation; number of invented ones |
| Answers right | 11 answers of round 1, DeepSeek as judge, the rule of [evaluation.md](evaluation.md): 2/3 of the facts and nothing against them |

## The choice: `q4`

- All three setups pass every rule. **Q5 is right in as many answers as Q4 (10 of 11)**, and it needed two more, so Q4 stays.
- `q4-cpu10` passes too, but on the same card it costs the same per hour and answers about 3 times slower. It would only pay off on a clearly
  cheaper card, and when we looked (2026-12-25) a 24 GB card cost almost as much as a 48 GB one.
- The one wrong answer is the same in all setups: B09, adding a printer by IP address. The expected fact "this method is obsolete" is not
  in the source the model got: it follows only from the outdated document that the bot hides. So it says nothing about quantization.
- In B09 `q4` and `q4-cpu10` began with `NOT_FOUND`, so the bot would have shown "not found"; `q5` explained the right way. One case, not a proof.
- Claude read the Q4 and Q5 answers next to the expected facts and agrees with the judge. The student has not read them yet.
- **Limit:** 11 answers on development questions cannot show a small difference in quality.

## How we choose

The cheapest setup that passes all of these: JSON success 100%, answers right at least 80%, p95 below 30 s (the time limit of the bot), and it
fits the card. If Q4 passes, Q5 is chosen only if it is right in at least two more of the 11 answers: one answer can be chance.

## Rehearsal at home, 2026-12-27

The real `UD-Q4_K_M` ran on the student's computer (RTX 5060 8 GB, 32 GB RAM, llama.cpp b13731 Vulkan) to test the program, one round.
**These numbers are not part of the comparison**: other hardware, another build, most experts in the normal memory.
Raw data: `evals/results/local_home.json`.

- The program worked without changes: 20 of 20 requests, none cut off, JSON valid in 8 of 8, no invented citations.
- Coded checks right in 7 of 9. B19 and B20 (ticket category) got `passwords` and `other` instead of `email` and `software`. Both can be
  argued; the expected answers stay as they were fixed before the first run.
- The text of the 11 answers is not judged yet.
- Whole answer: median 8.9 s, slowest 27.3 s; about 28 tokens per second; GPU memory peak 6.1 GiB.
- Options besides those of `deploy/start_qwen.sh`: `--n-cpu-moe 37 --no-repack -b 2048 -ub 2048`. With all experts in the normal memory and
  the default batch, the very first request took 100 s, part of it reading the model from the disk.
- The provider of the bot also worked with it: the health check and the integration test `test_real_model_answers[qwen]` passed.
- Not tested: the rental, the download on the server, the CUDA image, the tunnel, the whole chat with Qwen.

## Known weak points

- 20 prompts are few. Speed is reliable, quality only shows large differences.
- The model files were just downloaded and checked, so they may still be in the memory of the server: a real cold start can be slower.
- `q4-cpu10` depends on the processor of the rented machine, which is recorded.
- The judge is the model that Qwen is compared with later. The student should read the 11 answers too.
- A different machine for a repeated run makes the numbers not comparable: run all setups in one rental.

## Commands

```powershell
python scripts/bench_qwen.py run                     # on the rented server; finished setups are skipped
python deploy/vast.py destroy                        # first stop the payment, then judge
python scripts/bench_qwen.py judge --max-usd 0.05    # PAID, about 1-2 cents
python scripts/bench_qwen.py report                  # table and CSV
```
