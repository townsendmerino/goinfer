# The amd64 prefill gains at the default worker count (2026-12-03)

The two amd64 CPU prefill changes of 2026-12-03 (the activation fan-out, `docs/measurements/ks9-amd64-act-fanout-2026-12-03`, and aikit v1.86.0's int4 prefill
tile, `docs/measurements/ks9-amd64-w4a8-tile-2026-12-03`) were timed with the process held to 12 cores. goinfer's matmul width is `GOMAXPROCS`, 32 on the same
CPU. This record times them at that default, and asks whether the default is right.

**Answer.** On a steady clock, 32 workers is the fastest width and the two changes together cut the time to the first token 2.0 to 2.6 times. On this machine
with CPU boost on, 32 busy threads make the clock collapse, and there short prompts got slower. The default stays 32. `GOMAXPROCS` is the setting for a CPU that
cannot hold its clock at full width.

## Setup

- AMD Ryzen 9 5900XT (16 cores, 32 threads), 64 GB DDR4-3600, Linux 7.3.4 (`amd-pstate-epp`, `powersave`, `balance_performance`), checkpoints on local NVMe.
- Qwen2.5-Coder-0.5B and 1.5B (Q4_K_M GGUF at `int4`), Phi-3-mini-4k (`q4k`), greedy, 32 tokens after each prompt.
- `decoder/ks0_attribution_test.go:TestKS0_attribution` with a width switch added by `ks0-width.patch` (test only), one process a cell, arms in a palindrome
  (O N W G G W N O), exclusive timing lock, each cell started at 97% idle or more. None of these three runs has a void cell or swapped.
- Arms: **O** goinfer `0e8305140` with aikit v1.85.0 (before both changes); **N** goinfer `9443f652d` with aikit v1.86.0; **W** = N with matmul width 12;
  **G** = N with `GOMAXPROCS=16`; **P** = N with `GOMAXPROCS=12`. O and N run at the default, 32.
- The rules were written and committed before each run. `grade.py LOG PAIRS` reproduces the tables.

## Boost off: every arm at a steady 3.0 to 3.3 GHz (`boost-off.log`, 4 pairs a cell)

Median time to the first token, ms.

| cell | O, before | N, 32 workers | W, 12 workers | G, 16 | O ÷ N | N faster |
|---|---:|---:|---:|---:|---:|---|
| 0.5B, 128 tokens | 411 | **201** | 249 | 225 | 2.03× | 4 of 4 |
| 0.5B, 512 | 1,828 | **930** | 1,135 | 1,042 | 1.97× | 4 of 4 |
| 1.5B, 128 | 1,035 | **486** | 600 | 540 | 2.14× | 4 of 4 |
| 1.5B, 512 | 5,090 | **1,928** | 2,482 | 2,150 | 2.64× | 4 of 4 |

Decode, O ÷ N: 0.998 to 1.008×. W decodes at 0.958 to 0.994× of N.

## Boost on: the clock collapses at 32 threads (`boost-on.log`)

10 pairs at 128 and 512 tokens, 6 at 3,900. Median time to the first token, ms.

| cell | O, before | N, 32 workers | W, 12 workers | G, 16 | O ÷ N | N faster |
|---|---:|---:|---:|---:|---:|---|
| 0.5B, 128 tokens | 444 | 1,004 | 214 | 242 | **0.435×** | 0 of 10 |
| 0.5B, 512 | 2,306 | 3,145 | 945 | 1,126 | **0.742×** | 0 of 10 |
| 0.5B, 3,900 | 32,845 | 29,538 | 16,102 | 17,102 | 1.124× | 6 of 6 |
| 1.5B, 128 | 1,307 | 3,473 | 528 | 891 | **0.387×** | 0 of 10 |
| 1.5B, 512 | 6,912 | 6,465 | 2,089 | 2,789 | 1.071× | 8 of 10 |
| 1.5B, 3,900 | 64,027 | 55,246 | 23,950 | 26,599 | 1.179× | 6 of 6 |

- Median busy clock at 128 and 512 tokens: O 2.8 (0.5B) and 2.2 GHz (1.5B), N 1.15 and 1.04, W 4.3 and 4.2.
- Decode, O ÷ N: 0.998 to 1.043× over the six cells.
- **What collapses it.** The bare int4 tile on 32 threads fell to 0.76 GHz in 10 of 10 processes with boost on and held 3.27 GHz in 10 of 10 with it off
  (`tile-boost-on.log`, `tile-boost-off.log`). Which part limits it (board power delivery, CPU, firmware setting) is not known, nor is how common it is on other machines.

## `GOMAXPROCS=12`, nothing pinned (`gomaxprocs12.log`, 4 pairs a cell, boost on, maximum frequency limited to 4.0 GHz)

First token, N ÷ P: 1.75× and 2.75× (0.5B at 128 and 512), 2.74× and 1.89× (1.5B). P was faster in 16 of 16 pairs. The rule written first asked for 1.5× in every
pair; one pair of the 0.5B at 128 read 1.455×, so the rule is missed by that pair. Decode 0.977 to 1.030×.

## Memory

Peak resident memory moves by timing, not by working set. It falls in the first seconds of a process, when Go gives back what the loader left; a faster prompt has
filled more of its KV cache by then. Pinned to 12 cores, the aikit change reads +11.5 MiB on the 1.5B (0.9%, 10 of 10 pairs); here at the default it reads within 4 MiB on the
1.5B, and between −18 and +37 MiB on the 0.5B's short prompts. Accepted by the maintainer on 2026-12-03.

## What it does not say

One CPU and two or three models. A healthy machine of this kind with boost on was not available, so the size of the gain there, and how much a narrower width would
cost it, are not measured. No CPU with fewer cores was timed.
