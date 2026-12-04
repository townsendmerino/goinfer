# The prefill attention worker cap on x86: 16 instead of 6 (2026-12-04)

**Answer.** Letting prefill attention use up to 16 workers instead of 6 reads a 3,900-token prompt 2.04× as fast on the 0.5B, 1.36× on the 1.5B and 1.45× on phi3-mini, for 21 to 39 MiB more peak memory. At 512 tokens it is 1.25×, 1.07× and 1.03×, for 18 to 53 MiB. Nothing is slower, and the results are the same bits.

**Why 6 was there.** It is the M1 Pro's count of performance cores (`MaxAttnWorkers`), and prefill used it on every CPU. arm64 keeps it.

**Setup.** AMD Ryzen 9 5900XT (16 cores, 32 threads), CPU boost off (3.3 GHz ceiling), exclusive timing lock, 06:37 to 07:15 PST. goinfer `2b6d96303` with the quantizer fix of
[`ks12-x86-quantizer-stall-2026-12-03`](../ks12-x86-quantizer-stall-2026-12-03/README.md) on both sides. One binary; the cap is set by a test hook. One process a run of `TestKS0_attribution`. The quantizer fix is in every arm.

## Screen: 6, 8, 12, 16 and 32

Time to the first token as a speed-up over 6 (one process an arm), with peak memory in MiB:

| model | prompt | 8 | 12 | 16 | 32 |
|---|---:|---|---|---|---|
| 0.5B | 512 | 1.09× | 1.12× | 1.25× | 1.24× |
| 1.5B | 512 | 1.00× | 1.08× | 1.08× | 1.07× |
| phi3-mini | 512 | 1.05× | 1.07× | 1.07× | 1.05× |
| 0.5B | 3,900 | 1.34× | 1.35× | 2.06× | 2.03× |
| 1.5B | 3,900 | 1.00× | 1.36× | 1.36× | 1.36× |
| phi3-mini | 3,900 | 1.19× | 1.31× | 1.46× | 1.45× |
| all six, seconds | (6: 164.5) | 142.4 | 126.7 | **113.5** | 114.2 |

The gain follows how the heads divide: the 0.5B has 14 and the 1.5B has 12, so 12 workers give the 0.5B two heads each on 7 workers. The rule was the smallest cap whose total is within 3% of the best: 16.

## Gate: 16 against 6

A B B A, 4 pairs at 512 and 2 at 3,900:

| model | prompt | cap 6 | cap 16 | speed-up, each pair | peak memory (MiB) |
|---|---:|---:|---:|---|---|
| 0.5B | 512 | 0.925 s | 0.743 s | 1.249, 1.256, 1.234, 1.257 | 647 → 665 |
| 1.5B | 512 | 1.934 s | 1.805 s | 1.064, 1.075, 1.077, 1.063 | 1,506 → 1,559 |
| phi3-mini | 512 | 11.76 s | 11.39 s | 1.044, 1.041, 1.021, 1.022 | 2,860 → 2,879 |
| 0.5B | 3,900 | 20.08 s | 9.86 s | 2.018, 2.055 | 739 → 760 |
| 1.5B | 3,900 | 26.10 s | 19.23 s | 1.361, 1.354 | 1,675 → 1,714 |
| phi3-mini | 3,900 | 102.8 s | 70.9 s | 1.453, 1.447 | 5,716 → 5,750 |

**Rule, written before the run:** recommend it if every pair at 3,900 is at least 1.10× and no median is under 0.97. Both hold. All 66 cells (30 and 36) valid.

## Memory

Each worker holds its own scratch. The limit on all of it together, 256 MiB (`PrefillAttnScratchBudget`), is unchanged and still lowers the worker count on long prompts, and the memory check at load already reserves that whole 256 MiB. So the cap can use more of a reservation that exists, and cannot
exceed it. The measured rise is 18 to 53 MiB over these six cells.

## Same results

`TestPrefillAttnPoolInvariance` compares the prefill's output with 1, 6 and 16 workers, value for value, on both attention paths, at 64, 512 and 1,200 tokens on the 0.5B. It was also run once at 3,900. No float differs.

## What it does not say

One machine, one clock setting. A CPU with fewer than 16 hardware threads gets that many workers (never fewer than 6), which was not measured.

**Files.** `b.sh` (screen) and `c.sh` (gate, its arm chosen by `pick.py`) ran the cells through `cell.py`; `screen.txt` and `gate.txt` are the graders' output and the two `jsonl` files have every run.
