# Results: peer refresh against llama.cpp v1.3.0, CUDA (2027-01-01)

**goinfer built from `e0e51e4d0` (main that day, not a release),** against llama.cpp v1.3.0 (`f1abd29`) and Ollama v0.40.26, on an RTX 2070 SUPER (8 GB). Rules, pins and
the day's amendment are in [`registration.md`](registration.md), with [`run.sh`](run.sh) as the command of every part. Outcomes are the grader's (`repotool bench-peer-grade`,
and [`grade_lc.py`](grade_lc.py) for the conversation), by the bands registered there.

**In short:**

- **Larger than the card, llama.cpp's `--moe-cache-fit` changes the picture.** On the 35B's long conversation goinfer is 1.44 to 1.80× as fast as llama.cpp at its defaults on
  the first three requests. With `--moe-cache-fit`, which is off by default, llama.cpp is ahead of goinfer on all four: goinfer reads 0.41, 0.44, 0.56 and 0.62× of it.
  So goinfer is **not** ahead of llama.cpp on that model; it is ahead of the default arm only. The flag turns on a new expert cache and also raises the prompt batch from 512 to
  4,096 tokens. A [diagnostic reading](../llamacpp-1.3-batch-vs-cache-2027-01/README.md) later that day puts nearly all of the first request's gain in the batch.
- **The 26B:** decode is 1.57× Ollama and 1.56× llama.cpp at its defaults. Against llama.cpp `--moe-cache-fit` it reads 1.26×, every pair ahead, with no claim because
  llama.cpp's runs spread 5.4%. The first token is behind all three (0.67 to 0.76×).
- **Small dense models after a short prompt, defaults (`q4k`):** decode is still ahead of Ollama on all five (1.03 to 1.12×). Against llama.cpp it is ahead on the 1.5B, 7B and
  Phi-3 mini, and now LEVEL on the 0.5B (0.98×) and Gemma 3 1B (0.99×), which were AHEAD on 2026-12-23.
- **After 3,900 tokens, defaults:** decode is ahead of neither peer on any model, and the first token is behind both on all four.
- **`--quant int4`:** decode after a short prompt is ahead of Ollama on all four models and of llama.cpp on three (no claim on the 7B), 1.04 to 1.33×. The first token after
  3,900 tokens is ahead of both on the 1.5B and 7B (1.08 to 1.30×).
- **One row fell by more than 10% into BEHIND:** the 0.5B's `q4k` decode at 3,900 tokens against llama.cpp, 0.97× LEVEL to 0.86×. goinfer's own figure is 352.8 tok/s (352.7
  on 2026-12-23) and llama.cpp's is 409.8 (362.5). The times of the two days are context, not a graded comparison.
- **x86 CPU:** not run, because the processor's clock fell to a median 800 MHz in the check before it. The rows of 2026-12-19 stand.

## The machine that day

- Ryzen 9 5900XT, 62 GiB at 2,133 MT/s, Linux 7.3.8, processor boost on, governor `powersave`. Timed 17:08 to 17:39 PST under the exclusive timing lock, every checkpoint on
  local NVMe.
- **It had stopped uncleanly at 14:47 PST that day** and came back at 16:19. The maintainer said on 2027-01-01 that it was a power cut. The kernel log showed no GPU, memory, processor, thermal or disk error
  before, between or after the parts.
- **The home filesystem was 99% full** (26 GB free).
- **The driver is 620.85.02;** it was 620.70.06 on 2026-12-23. The kernel, the goinfer commit and both peers' versions differ too, so the 2026-12-23 column is that day's ratio
  printed for context. A changed ratio has no single cause, and no time here is graded against that day's.
- **The card was shared with a desktop:** 604 MiB in use at idle.
- **The first cell started at a load average of 6.97,** left over from the clock check and under the registered cap of 8.
- **The photo server:** its machine-learning container was paused for the preflight and its process ended when it was resumed, so it was not running during the timed parts.
  It was started again afterwards. Its web server had been stopped two days earlier.
- **Processor clock beside the MoE parts:** it held. With 16 processors busy, llama.cpp's decode of the 26B ran at a median 4.0 GHz. The peers' first token on the 26B, with
  about 4 busy, ran at a median 2.6 GHz; whether that cost them time was not measured.

## How to read the tables

- **Ratio:** goinfer over the peer for decode, the peer over goinfer for the first token, so above 1 is goinfer faster. It is the median pair.
- **"No claim (spread)":** one arm's own runs differ by more than 5%, so the row is AMBIGUOUS whatever its ratio.
- **"llama.cpp"** alone is llama.cpp at its defaults. The arm with the expert cache is always "llama.cpp `--moe-cache-fit`".
- **Memory:** LOWER and HIGHER are goinfer's against the peer; LEVEL means the gap did not hold in every run, not that the two are equal. Host memory is `VmHWM` summed over the
  server's processes, which counts file pages in memory. goinfer's 26B read 26,729 MiB in one session and 16,180 in another with the same flags, so read those rows loosely.
- **Models:** `0.5B` and `1.5B` are Qwen2.5-Coder, `7B` is Qwen2.5 7B Instruct, `M26` is Gemma 4 26B-A4B. Every engine read the same Q4_K_M file, except that goinfer read an
  int4 `.giw` of the 26B.
- **Sampled** is temperature 0.8, top-k 40, top-p 0.9, sent to every engine.

## Larger than the card

### Qwen3.6-35B-A3B in one conversation, context 32,768

Seconds a request, two passes each, in the order A B C C B A. goinfer loads at int4.

| request | goinfer | llama.cpp | ratio (pairs) | outcome | llama.cpp `--moe-cache-fit` | ratio (pairs) | outcome | 2026-12-23, llama.cpp v1.2.0 |
|---|---|---|---|---|---|---|---|---|
| r1: a 16,375-token prompt, one token out | 30.96, 31.08 | 55.75, 52.74 | 1.75 (1.697 to 1.800) | **AHEAD** | 12.71, 12.70 | 0.41 (0.409 to 0.411) | **BEHIND** | 1.17 AHEAD |
| r2: 8,178 tokens added, one token out | 17.29, 17.29 | 27.29, 27.25 | 1.58 (1.576 to 1.578) | **AHEAD** | 7.68, 7.67 | 0.44 (0.444 to 0.444) | **BEHIND** | 1.12 AHEAD |
| r3: 2,070 tokens added, one token out | 4.91, 4.92 | 7.15, 7.06 | 1.45 (1.436 to 1.458) | **AHEAD** | 2.74, 2.75 | 0.56 (0.559 to 0.559) | **BEHIND** | 1.08 AHEAD |
| r4: the same prompt again, 64 tokens out | 2.58, 2.57 | 1.95, 1.79 | 0.73 (0.695 to 0.758) | **BEHIND** | 1.60, 1.60 | 0.62 (0.623 to 0.623) | **BEHIND** | 0.70 BEHIND |

- **Settings the fit chose:** `-cmoe --moe-cache-mib 2708 --moe-cache-host-mib 0 --moe-cache-cpu-share 0.00 -lm none -t 16 -tb 16 -ub 4096 -b 4096`, a cache of 20% of the
  experts. It also raises the prompt batch to 4,096 tokens, so this run does not say how much of the gain is the cache and how much the batch.
  The later [diagnostic reading](../llamacpp-1.3-batch-vs-cache-2027-01/README.md) does, for r1: 55.6 s at the defaults, 14.5 s with the batch alone, 12.8 s with the flag.
- **goinfer's expert cache** held 52 slots a layer and hit 21 to 25% of the time on r1 to r3, 67% on r4.
- **Peak memory, host and card, MiB:** goinfer 28,506 and 6,986; llama.cpp 20,396 and 6,100; llama.cpp `--moe-cache-fit` 20,353 and 6,164. No server swapped.
- **r4's tokens:** goinfer wrote 64, llama.cpp 61 and the fit arm 60, so the peers did slightly less work. goinfer's text matches its earlier reference on r1 to r3 and not on
  r4, as on 2026-12-23; the cause is not known.

### Gemma 4 26B-A4B, context 2,048

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (pairs) | outcome | 2026-12-23 | host MiB, goinfer / peer | device MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|---|---|
| M26 | 128 | greedy | Ollama | 48.0 | 30.6 | 1.57 (1.532 to 1.569) | **AHEAD** | 1.57 AHEAD | 26,729 / 19,588 (HIGHER) | 6,906 / 6,106 (HIGHER) |
| M26 | 128 | greedy | llama.cpp | 48.0 | 30.7 | 1.56 (1.555 to 1.593) | **AHEAD** | not read | 26,729 / 18,416 (HIGHER) | 6,906 / 6,210 (HIGHER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (pairs) | outcome | 2026-12-23 | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|---|
| M26 | 512 | Ollama | 1,754 | 1,235 | 0.70 (0.700 to 0.708) | **BEHIND** | 0.70 BEHIND | 0.5% / 0.6% |
| M26 | 512 | llama.cpp | 1,754 | 1,329 | 0.76 (0.746 to 0.761) | **BEHIND** | not read | 0.5% / 2.2% |

**Against llama.cpp `--moe-cache-fit`,** in its own session with goinfer read again:

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (pairs) | outcome | 2026-12-23 | host MiB, goinfer / peer | device MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|---|---|
| M26 | 128 | greedy | llama.cpp `--moe-cache-fit` | 47.9 | 38.0 | 1.26 (1.259 to 1.302) | AMBIGUOUS-HIGH, no claim (spread) | not read | 16,180 / 18,646 (LOWER) | 6,906 / 6,060 (HIGHER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (pairs) | outcome | 2026-12-23 | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|---|
| M26 | 512 | llama.cpp `--moe-cache-fit` | 1,752 | 1,174 | 0.67 (0.652 to 0.684) | **BEHIND** | not read | 0.9% / 4.1% |

- **Settings the fit chose:** `-cmoe --moe-cache-mib 3320 --moe-cache-host-mib 0 --moe-cache-cpu-share 0.00 -lm none -t 16 -tb 16 -ub 2048`, a cache of 27% of the experts.
- goinfer's expert cache held 40 slots a layer.
- The 26B did not run on llama.cpp v1.2.0 on 2026-12-23, so those rows have no earlier reading.

## Dense models at the defaults: no `--quant`, which loads these files at `q4k`

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (pairs) | outcome | 2026-12-23 | host MiB, goinfer / peer | device MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|---|---|
| 0.5B | 128 | greedy | Ollama | 429.1 | 406.4 | 1.06 (1.056 to 1.059) | **AHEAD** | 1.07 AHEAD | 1,892 / 1,358 (LEVEL) | 974 / 592 (HIGHER) |
| 0.5B | 128 | greedy | llama.cpp | 429.1 | 440.4 | 0.98 (0.974 to 0.977) | **LEVEL** | 1.12 AHEAD | 1,892 / 1,081 (HIGHER) | 974 / 584 (HIGHER) |
| 0.5B | 128 | sampled | Ollama | 421.3 | 405.8 | 1.04 (1.038 to 1.040) | **AHEAD** | 1.04 AHEAD | 1,892 / 1,358 (LEVEL) | 974 / 592 (HIGHER) |
| 0.5B | 128 | sampled | llama.cpp | 421.3 | 441.1 | 0.95 (0.954 to 0.957) | **BEHIND** | 1.09 AHEAD | 1,892 / 1,081 (HIGHER) | 974 / 584 (HIGHER) |
| 0.5B | 3,900 | greedy | Ollama | 352.8 | 382.9 | 0.92 (0.919 to 0.926) | **BEHIND** | 0.93 BEHIND | 1,892 / 1,358 (LEVEL) | 974 / 592 (HIGHER) |
| 0.5B | 3,900 | greedy | llama.cpp | 352.8 | 409.8 | 0.86 (0.861 to 0.863) | **BEHIND** | 0.97 LEVEL | 1,892 / 1,081 (HIGHER) | 974 / 584 (HIGHER) |
| 1.5B | 128 | greedy | Ollama | 268.1 | 239.1 | 1.12 (1.121 to 1.143) | **AHEAD** | 1.13 AHEAD | 2,299 / 1,582 (HIGHER) | 1,838 / 1,246 (HIGHER) |
| 1.5B | 128 | greedy | llama.cpp | 268.1 | 241.1 | 1.11 (1.112 to 1.116) | **AHEAD** | 1.13 AHEAD | 2,299 / 1,495 (HIGHER) | 1,838 / 1,236 (HIGHER) |
| 1.5B | 3,900 | greedy | Ollama | 227.8 | 222.1 | 1.03 (1.024 to 1.031) | AMBIGUOUS-HIGH, no claim | 1.03 AHEAD | 2,299 / 1,582 (HIGHER) | 1,838 / 1,246 (HIGHER) |
| 1.5B | 3,900 | greedy | llama.cpp | 227.8 | 222.7 | 1.02 (1.023 to 1.025) | **LEVEL** | 1.04 AHEAD | 2,299 / 1,495 (HIGHER) | 1,838 / 1,236 (HIGHER) |
| 7B | 128 | greedy | Ollama | 81.8 | 79.1 | 1.03 (1.033 to 1.042) | **AHEAD** | 1.04 AHEAD | 6,485 / 4,959 (HIGHER) | 5,784 / 4,668 (HIGHER) |
| 7B | 128 | greedy | llama.cpp | 81.8 | 79.2 | 1.03 (1.032 to 1.034) | **AHEAD** | 1.04 AHEAD | 6,485 / 4,897 (HIGHER) | 5,784 / 4,636 (HIGHER) |
| 7B | 3,900 | greedy | Ollama | 72.3 | 75.4 | 0.96 (0.959 to 0.961) | **BEHIND** | 0.96 BEHIND | 6,485 / 4,959 (HIGHER) | 5,784 / 4,668 (HIGHER) |
| 7B | 3,900 | greedy | llama.cpp | 72.3 | 75.4 | 0.96 (0.959 to 0.961) | **BEHIND** | 0.97 BEHIND | 6,485 / 4,897 (HIGHER) | 5,784 / 4,636 (HIGHER) |
| gemma3-1b | 128 | greedy | Ollama | 243.9 | 231.3 | 1.05 (1.053 to 1.057) | **AHEAD** | 1.06 AHEAD | 2,990 / 1,547 (HIGHER) | 1,548 / 988 (HIGHER) |
| gemma3-1b | 128 | greedy | llama.cpp | 243.9 | 246.8 | 0.99 (0.986 to 0.988) | **LEVEL** | 1.09 AHEAD | 2,990 / 1,448 (HIGHER) | 1,548 / 1,004 (HIGHER) |
| gemma3-1b | 3,900 | greedy | Ollama | 197.5 | 226.7 | 0.87 (0.870 to 0.874) | **BEHIND** | 0.88 BEHIND | 2,990 / 1,547 (HIGHER) | 1,548 / 988 (HIGHER) |
| gemma3-1b | 3,900 | greedy | llama.cpp | 197.5 | 243.1 | 0.81 (0.811 to 0.816) | **BEHIND** | 0.89 BEHIND | 2,990 / 1,448 (HIGHER) | 1,548 / 1,004 (HIGHER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (pairs) | outcome | 2026-12-23 | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|---|
| 0.5B | 128 | Ollama | 20.4 | 15.4 | 0.77 (0.708 to 0.848) | AMBIGUOUS-LOW, no claim (spread) | 0.73 AMBIGUOUS | 6.4% / 12.8% |
| 0.5B | 128 | llama.cpp | 20.4 | 13.9 | 0.67 (0.633 to 0.768) | AMBIGUOUS-LOW, no claim (spread) | 0.69 AMBIGUOUS | 6.4% / 23.1% |
| 0.5B | 512 | Ollama | 50.0 | 35.4 | 0.69 (0.611 to 0.735) | AMBIGUOUS-LOW, no claim (spread) | 0.68 AMBIGUOUS | 5.4% / 17.1% |
| 0.5B | 512 | llama.cpp | 50.0 | 35.0 | 0.70 (0.690 to 0.733) | AMBIGUOUS-LOW, no claim (spread) | 0.74 AMBIGUOUS | 5.4% / 10.9% |
| 0.5B | 3,900 | Ollama | 422.9 | 240.1 | 0.57 (0.562 to 0.575) | **BEHIND** | 0.57 BEHIND | 0.7% / 2.6% |
| 0.5B | 3,900 | llama.cpp | 422.9 | 237.0 | 0.56 (0.551 to 0.564) | **BEHIND** | 0.56 BEHIND | 0.7% / 2.7% |
| 1.5B | 128 | Ollama | 52.0 | 27.1 | 0.54 (0.426 to 0.572) | AMBIGUOUS-LOW, no claim (spread) | 0.52 AMBIGUOUS | 17.4% / 16.4% |
| 1.5B | 128 | llama.cpp | 52.0 | 24.2 | 0.48 (0.416 to 0.543) | AMBIGUOUS-LOW, no claim (spread) | 0.52 AMBIGUOUS | 17.4% / 12.5% |
| 1.5B | 512 | Ollama | 80.5 | 68.9 | 0.86 (0.842 to 0.877) | AMBIGUOUS-LOW, no claim (spread) | 0.85 AMBIGUOUS | 2.4% / 6.1% |
| 1.5B | 512 | llama.cpp | 80.5 | 72.5 | 0.90 (0.887 to 0.948) | AMBIGUOUS-LOW, no claim (spread) | 0.91 AMBIGUOUS | 2.4% / 6.3% |
| 1.5B | 3,900 | Ollama | 593.8 | 567.8 | 0.95 (0.931 to 0.959) | **BEHIND** | 0.95 BEHIND | 0.7% / 2.9% |
| 1.5B | 3,900 | llama.cpp | 593.8 | 549.0 | 0.92 (0.901 to 0.928) | **BEHIND** | 0.93 BEHIND | 0.7% / 2.7% |
| 7B | 128 | Ollama | 194.9 | 74.2 | 0.41 (0.366 to 0.443) | AMBIGUOUS-LOW, no claim (spread) | 0.40 AMBIGUOUS | 18.9% / 14.9% |
| 7B | 128 | llama.cpp | 194.9 | 71.3 | 0.40 (0.357 to 0.425) | AMBIGUOUS-LOW, no claim (spread) | 0.40 AMBIGUOUS | 18.9% / 19.2% |
| 7B | 512 | Ollama | 320.6 | 251.6 | 0.79 (0.775 to 0.809) | **BEHIND** | 0.78 BEHIND | 1% / 3.5% |
| 7B | 512 | llama.cpp | 320.6 | 269.1 | 0.84 (0.829 to 0.851) | **BEHIND** | 0.83 BEHIND | 1% / 3% |
| 7B | 3,900 | Ollama | 2,364 | 2,038 | 0.86 (0.844 to 0.874) | **BEHIND** | 0.86 BEHIND | 0.6% / 3.1% |
| 7B | 3,900 | llama.cpp | 2,364 | 1,990 | 0.84 (0.829 to 0.843) | **BEHIND** | 0.84 BEHIND | 0.6% / 1.3% |
| gemma3-1b | 128 | Ollama | 37.0 | 28.2 | 0.86 (0.728 to 0.889) | AMBIGUOUS-LOW, no claim (spread) | 0.82 AMBIGUOUS | 17.9% / 20.6% |
| gemma3-1b | 128 | llama.cpp | 37.0 | 30.4 | 0.84 (0.801 to 0.958) | AMBIGUOUS-LOW, no claim (spread) | 0.86 AMBIGUOUS | 17.9% / 7.6% |
| gemma3-1b | 512 | Ollama | 93.8 | 61.1 | 0.65 (0.642 to 0.688) | AMBIGUOUS-LOW, no claim (spread) | 0.66 BEHIND | 1.6% / 6.1% |
| gemma3-1b | 512 | llama.cpp | 93.8 | 63.0 | 0.67 (0.659 to 0.675) | **BEHIND** | 0.68 BEHIND | 1.6% / 1% |
| gemma3-1b | 3,900 | Ollama | 663.3 | 371.6 | 0.56 (0.557 to 0.564) | **BEHIND** | 0.56 BEHIND | 0.8% / 0.8% |
| gemma3-1b | 3,900 | llama.cpp | 663.3 | 364.6 | 0.55 (0.543 to 0.554) | **BEHIND** | 0.55 BEHIND | 0.8% / 1.2% |

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (pairs) | outcome | 2026-12-23 | host MiB, goinfer / peer | device MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|---|---|
| phi3-mini | 128 | greedy | Ollama | 137.3 | 130.9 | 1.05 (1.049 to 1.050) | **AHEAD** | 1.05 AHEAD | 3,978 / 5,449 (LEVEL) | 6,406 / 3,972 (HIGHER) |
| phi3-mini | 128 | greedy | llama.cpp | 137.3 | 131.4 | 1.04 (1.045 to 1.045) | **AHEAD** | 1.05 AHEAD | 3,978 / 5,211 (LEVEL) | 6,406 / 3,972 (HIGHER) |
| phi3-mini | 128 | sampled | Ollama | 136.2 | 130.6 | 1.04 (1.043 to 1.044) | **AHEAD** | 1.04 AHEAD | 3,978 / 5,449 (LEVEL) | 6,406 / 3,972 (HIGHER) |
| phi3-mini | 128 | sampled | llama.cpp | 136.2 | 131.0 | 1.04 (1.037 to 1.041) | **AHEAD** | 1.04 AHEAD | 3,978 / 5,211 (LEVEL) | 6,406 / 3,972 (HIGHER) |
| phi3-mini | 1,024 | greedy | Ollama | 108.6 | 108.6 | 1.00 (0.999 to 1.000) | **LEVEL** | 1.00 LEVEL | 3,978 / 5,449 (LEVEL) | 6,406 / 3,972 (HIGHER) |
| phi3-mini | 1,024 | greedy | llama.cpp | 108.6 | 109.3 | 0.99 (0.993 to 0.994) | **LEVEL** | 1.00 LEVEL | 3,978 / 5,211 (LEVEL) | 6,406 / 3,972 (HIGHER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (pairs) | outcome | 2026-12-23 | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|---|
| phi3-mini | 128 | Ollama | 117.5 | 61.0 | 0.52 (0.515 to 0.528) | **BEHIND** | 0.52 BEHIND | 0.9% / 3.4% |
| phi3-mini | 128 | llama.cpp | 117.5 | 59.0 | 0.50 (0.494 to 0.520) | **BEHIND** | 0.50 BEHIND | 0.9% / 4.4% |
| phi3-mini | 512 | Ollama | 218.5 | 205.9 | 0.94 (0.826 to 1.054) | AMBIGUOUS-LOW, no claim (spread) | 0.92 AMBIGUOUS | 3.2% / 23% |
| phi3-mini | 512 | llama.cpp | 218.5 | 197.9 | 0.90 (0.835 to 0.940) | AMBIGUOUS-LOW, no claim (spread) | 0.92 AMBIGUOUS | 3.2% / 10.7% |
| phi3-mini | 1,024 | Ollama | 428.3 | 380.8 | 0.89 (0.846 to 0.899) | AMBIGUOUS-LOW, no claim (spread) | 0.90 AMBIGUOUS | 0.7% / 6.3% |
| phi3-mini | 1,024 | llama.cpp | 428.3 | 383.4 | 0.90 (0.835 to 0.898) | AMBIGUOUS-LOW, no claim (spread) | 0.89 AMBIGUOUS | 0.7% / 7.3% |

Phi-3 mini stops at 1,024 tokens, inside the model's 2,047-token window, which goinfer applies and the peers do not.

## Dense models with `--quant int4`

Graded against the same peer runs as the defaults.

| model | depth | sampling | peer | goinfer tok/s | peer tok/s | median ratio (pairs) | outcome | 2026-12-23 | host MiB, goinfer / peer | device MiB, goinfer / peer |
|---|---:|---|---|---:|---:|---|---|---|---|---|
| 0.5B | 128 | greedy | Ollama | 539.6 | 406.4 | 1.33 (1.326 to 1.328) | **AHEAD** | 1.33 AHEAD | 936 / 1,358 (LOWER) | 670 / 592 (HIGHER) |
| 0.5B | 128 | greedy | llama.cpp | 539.6 | 440.4 | 1.23 (1.223 to 1.225) | **AHEAD** | 1.40 AHEAD | 936 / 1,081 (LOWER) | 670 / 584 (HIGHER) |
| 0.5B | 128 | sampled | Ollama | 525.3 | 405.8 | 1.30 (1.293 to 1.296) | **AHEAD** | 1.30 AHEAD | 936 / 1,358 (LOWER) | 670 / 592 (HIGHER) |
| 0.5B | 128 | sampled | llama.cpp | 525.3 | 441.1 | 1.19 (1.191 to 1.192) | **AHEAD** | 1.36 AHEAD | 936 / 1,081 (LOWER) | 670 / 584 (HIGHER) |
| 0.5B | 3,900 | greedy | Ollama | 423.6 | 382.9 | 1.10 (1.100 to 1.109) | **AHEAD** | 1.11 AHEAD | 936 / 1,358 (LOWER) | 670 / 592 (HIGHER) |
| 0.5B | 3,900 | greedy | llama.cpp | 423.6 | 409.8 | 1.03 (1.030 to 1.034) | **AHEAD** | 1.17 AHEAD | 936 / 1,081 (LOWER) | 670 / 584 (HIGHER) |
| 1.5B | 128 | greedy | Ollama | 264.5 | 239.1 | 1.11 (1.105 to 1.106) | **AHEAD** | 1.11 AHEAD | 2,038 / 1,582 (LEVEL) | 1,820 / 1,246 (HIGHER) |
| 1.5B | 128 | greedy | llama.cpp | 264.5 | 241.1 | 1.10 (1.078 to 1.097) | **AHEAD** | 1.11 AHEAD | 2,038 / 1,495 (LEVEL) | 1,820 / 1,236 (HIGHER) |
| 1.5B | 3,900 | greedy | Ollama | 224.5 | 222.1 | 1.01 (1.011 to 1.014) | **LEVEL** | 1.02 LEVEL | 2,038 / 1,582 (LEVEL) | 1,820 / 1,246 (HIGHER) |
| 1.5B | 3,900 | greedy | llama.cpp | 224.5 | 222.7 | 1.01 (1.008 to 1.011) | **LEVEL** | 1.03 AMBIGUOUS | 2,038 / 1,495 (LEVEL) | 1,820 / 1,236 (HIGHER) |
| 7B | 128 | greedy | Ollama | 82.2 | 79.1 | 1.04 (1.035 to 1.040) | **AHEAD** | 1.04 AHEAD | 5,946 / 4,959 (LEVEL) | 5,620 / 4,668 (HIGHER) |
| 7B | 128 | greedy | llama.cpp | 82.2 | 79.2 | 1.04 (1.027 to 1.039) | AMBIGUOUS-HIGH, no claim | 1.05 AHEAD | 5,946 / 4,897 (LEVEL) | 5,620 / 4,636 (HIGHER) |
| 7B | 3,900 | greedy | Ollama | 72.8 | 75.4 | 0.97 (0.965 to 0.967) | **BEHIND** | 0.97 BEHIND | 5,946 / 4,959 (LEVEL) | 5,620 / 4,668 (HIGHER) |
| 7B | 3,900 | greedy | llama.cpp | 72.8 | 75.4 | 0.97 (0.965 to 0.966) | **BEHIND** | 0.97 LEVEL | 5,946 / 4,897 (LEVEL) | 5,620 / 4,636 (HIGHER) |
| gemma3-1b | 128 | greedy | Ollama | 295.0 | 231.3 | 1.27 (1.275 to 1.278) | **AHEAD** | 1.28 AHEAD | 1,541 / 1,547 (LEVEL) | 1,200 / 988 (HIGHER) |
| gemma3-1b | 128 | greedy | llama.cpp | 295.0 | 246.8 | 1.20 (1.193 to 1.196) | **AHEAD** | 1.31 AHEAD | 1,541 / 1,448 (LEVEL) | 1,200 / 1,004 (HIGHER) |
| gemma3-1b | 3,900 | greedy | Ollama | 229.8 | 226.7 | 1.01 (1.011 to 1.015) | **LEVEL** | 1.02 LEVEL | 1,541 / 1,547 (LEVEL) | 1,200 / 988 (HIGHER) |
| gemma3-1b | 3,900 | greedy | llama.cpp | 229.8 | 243.1 | 0.95 (0.945 to 0.948) | **BEHIND** | 1.04 AHEAD | 1,541 / 1,448 (LEVEL) | 1,200 / 1,004 (HIGHER) |

| model | tokens | peer | goinfer ms | peer ms | median ratio (pairs) | outcome | 2026-12-23 | spread, goinfer / peer |
|---|---:|---|---:|---:|---|---|---|---|
| 0.5B | 128 | Ollama | 17.1 | 15.4 | 0.90 (0.809 to 1.168) | AMBIGUOUS-LOW, no claim (spread) | 0.97 AMBIGUOUS | 29.5% / 12.8% |
| 0.5B | 128 | llama.cpp | 17.1 | 13.9 | 0.80 (0.749 to 0.901) | AMBIGUOUS-LOW, no claim (spread) | 0.93 AMBIGUOUS | 29.5% / 23.1% |
| 0.5B | 512 | Ollama | 23.9 | 35.4 | 1.45 (1.322 to 1.515) | AMBIGUOUS-HIGH, no claim (spread) | 1.44 AMBIGUOUS | 7.1% / 17.1% |
| 0.5B | 512 | llama.cpp | 23.9 | 35.0 | 1.47 (1.407 to 1.638) | AMBIGUOUS-HIGH, no claim (spread) | 1.57 AMBIGUOUS | 7.1% / 10.9% |
| 0.5B | 3,900 | Ollama | 234.0 | 240.1 | 1.02 (1.012 to 1.048) | AMBIGUOUS-HIGH, no claim | 1.03 AMBIGUOUS | 1.4% / 2.6% |
| 0.5B | 3,900 | llama.cpp | 234.0 | 237.0 | 1.02 (0.993 to 1.028) | **LEVEL** | 1.02 LEVEL | 1.4% / 2.7% |
| 1.5B | 128 | Ollama | 36.4 | 27.1 | 0.77 (0.520 to 0.808) | AMBIGUOUS-LOW, no claim (spread) | 0.73 AMBIGUOUS | 32.9% / 16.4% |
| 1.5B | 128 | llama.cpp | 36.4 | 24.2 | 0.68 (0.507 to 0.767) | AMBIGUOUS-LOW, no claim (spread) | 0.73 AMBIGUOUS | 32.9% / 12.5% |
| 1.5B | 512 | Ollama | 56.7 | 68.9 | 1.22 (1.211 to 1.265) | AMBIGUOUS-HIGH, no claim (spread) | 1.24 AMBIGUOUS | 3.4% / 6.1% |
| 1.5B | 512 | llama.cpp | 56.7 | 72.5 | 1.27 (1.262 to 1.350) | AMBIGUOUS-HIGH, no claim (spread) | 1.31 AMBIGUOUS | 3.4% / 6.3% |
| 1.5B | 3,900 | Ollama | 435.6 | 567.8 | 1.30 (1.268 to 1.309) | **AHEAD** | 1.29 AHEAD | 0.9% / 2.9% |
| 1.5B | 3,900 | llama.cpp | 435.6 | 549.0 | 1.26 (1.228 to 1.270) | **AHEAD** | 1.26 AHEAD | 0.9% / 2.7% |
| 7B | 128 | Ollama | 140.3 | 74.2 | 0.54 (0.483 to 0.587) | AMBIGUOUS-LOW, no claim (spread) | 0.55 AMBIGUOUS | 21% / 14.9% |
| 7B | 128 | llama.cpp | 140.3 | 71.3 | 0.53 (0.471 to 0.562) | AMBIGUOUS-LOW, no claim (spread) | 0.54 AMBIGUOUS | 21% / 19.2% |
| 7B | 512 | Ollama | 244.4 | 251.6 | 1.03 (1.022 to 1.050) | AMBIGUOUS-HIGH, no claim | 1.03 AMBIGUOUS | 1.6% / 3.5% |
| 7B | 512 | llama.cpp | 244.4 | 269.1 | 1.10 (1.076 to 1.122) | **AHEAD** | 1.10 AHEAD | 1.6% / 3% |
| 7B | 3,900 | Ollama | 1,850 | 2,038 | 1.10 (1.082 to 1.117) | **AHEAD** | 1.10 AHEAD | 0.2% / 3.1% |
| 7B | 3,900 | llama.cpp | 1,850 | 1,990 | 1.08 (1.062 to 1.076) | **AHEAD** | 1.08 AHEAD | 0.2% / 1.3% |
| gemma3-1b | 128 | Ollama | 25.8 | 28.2 | 1.17 (0.993 to 1.310) | AMBIGUOUS-HIGH, no claim (spread) | 1.14 AMBIGUOUS | 17% / 20.6% |
| gemma3-1b | 128 | llama.cpp | 25.8 | 30.4 | 1.22 (1.092 to 1.274) | AMBIGUOUS-HIGH, no claim (spread) | 1.25 AMBIGUOUS | 17% / 7.6% |
| gemma3-1b | 512 | Ollama | 47.5 | 61.1 | 1.31 (1.277 to 1.320) | AMBIGUOUS-HIGH, no claim (spread) | 1.28 AMBIGUOUS | 6.1% / 6.1% |
| gemma3-1b | 512 | llama.cpp | 47.5 | 63.0 | 1.32 (1.295 to 1.375) | AMBIGUOUS-HIGH, no claim (spread) | 1.32 AMBIGUOUS | 6.1% / 1% |
| gemma3-1b | 3,900 | Ollama | 318.9 | 371.6 | 1.17 (1.046 to 1.173) | AMBIGUOUS-HIGH, no claim (spread) | 1.16 AHEAD | 12.4% / 0.8% |
| gemma3-1b | 3,900 | llama.cpp | 318.9 | 364.6 | 1.14 (1.018 to 1.153) | AMBIGUOUS-HIGH, no claim (spread) | 1.15 AHEAD | 12.4% / 1.2% |

## Void cells

**One session was void:** the first `moe-fit`, at 17:22 to 17:25 PST, because goinfer's server swapped 122.1 MiB. The whole part was run again at 17:36 and that run is the one
graded. The void session is kept in `results-cuda-2027-01-01/moe-fit-void1`. Nothing else was void.

## x86 CPU

Not run. The registered check read a 3,900-token prompt with llama.cpp at its default threads. Over 77 samples with 16 or more processors busy the clock's median was 800 MHz and its
lowest 569, under the registered 2.0 GHz floor.

**2027-01-01:** the maintainer decided to keep the 2026-12-19 x86 rows until the clock fault is fixed.

## Files

- `results-cuda-2027-01-01/`: each part's `decode.json`, `prefill.json` and grade file, the conversation's requests in `long/`, every server log in `serve-logs.tar.gz`, and in
  `logs/` the provenance, the commands' output and the processor's clock once a second. Home folders, the machine's name and the photo server's container names were replaced.
- [`mk_tables.py`](mk_tables.py) prints the tables here from the grade files and 2026-12-23's.
