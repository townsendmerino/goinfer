# KS0 on nobara: the CPU token and prefill pass, priced per component (Ryzen 9 5900XT, 2026-12-01)

KS0 is the pricing step of the CPU kernel-speed campaign. Its pre-registration, with amendments 1 and 2 made before the data they
govern, is in the private notes (`tasks/task-cpu-kernel-speed-2026-12.md`, § "KS0"). This record holds nobara's readings: a1 the
read ladder, a2 the one-core roofs, a3 the decode attribution, a4 the prefill attribution, b the fan-out widths, and d the peer
"before" rows. The M1 Pro's half (KS0M) is ks-mac's.

**This box changed CPU on 2026-11-30.** Every earlier x86 row in this repository is a Ryzen 7 3700X row. None of the numbers here
is comparable with them, and nothing here is a campaign gain.

## Provenance

| | |
|---|---|
| box | `nobara-pc`, **AMD Ryzen 9 5900XT** (Zen 3, 16 cores / 32 threads, two CCDs of 32 MiB L3; L1d 32K 8-way, L2 512K 8-way), microcode `0xa201213`, 64 GB RAM (four DMI slots; **speed and channels unknown**: `dmidecode` needs a password here) |
| OS | Nobara 44, kernel `7.3.4-202.nobara.fc44`, `amd-pstate-epp`, governor `powersave`, EPP `balance_performance`, boost on, SMT on, THP `always` |
| goinfer | `1b575c668` plus the KS0 tests (window 1); `5cdb2e0a2` (windows 2 and later, the same code committed) |
| aikit | v1.82.0 (goinfer's pin); the roofline tool at aikit `main` `1945a06` |
| models | `~/models` on local NVMe: qwen2.5-coder 0.5B and 1.5B q4_K_M at `int4` (W4A8, f16 group scales), phi3-mini-4k q4 at `q4k` (as the file stores it), the quants `bench_peer.py` serves |
| settings | in-process, `Backend: "cpu"`, GOMAXPROCS 32, linalg width 0 (= 32), attention fan-out `MaxAttnWorkers` = 6, CPU KV **f32** (the served default: `--kv auto` is f32 on the CPU), greedy |
| lock | each window held the exclusive timing lock; each cell started at a 1-minute load under 1.0 (logged per cell) |
| perf | `perf` 7.1.3, `perf_event_paranoid` −1 (installed and set by Francis at 08:44 PST, until the next reboot) |

Logs: `window1.log` (a1 to a3), `window2.log` (the a3 phi3-mini depth-128 re-run, a4, the bytes run), `window3.log` (b),
`window4.log` (the attention cap on phi3-mini and the 0.5B), `d/` (the peer rows), `profile/` (the prefill profile slot's logs and
`perf stat` counters), `ks7-w16-*.log` (the 16-worker scatter repro). Scripts: `run-a.sh`, `run-w.sh`, `run-d.sh`, `run-d2fix.sh`,
`run-cc.sh`, `int8peak.c`, `ks0_table.py`. The tests are in `decoder/r9_decode_attribution_test.go` (`TestKS0_*`).

## a1. The read ladder (`scripts/readbw.c`, 2 GiB, median of 7)

GB/s. "spread" is `OMP_PLACES=cores OMP_PROC_BIND=spread` (one thread per core, both CCDs, up to 16); "packed" is
`OMP_PLACES=threads OMP_PROC_BIND=close` (SMT siblings and one CCD first).

| contiguous slice per thread | 1 | 2 | 4 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spread | 45.6 | 54.3 | **54.4** | 53.1 | 52.7 | 49.2 | 50.8 | 47.6 | 49.0 |
| packed | 45.6 | 50.8 | 49.3 | 47.3 | 45.5 | 43.1 | 43.4 | 47.5 | 49.2 |

**The ceiling used below is 54.4 GB/s** (contiguous, spread, 4 threads; with software prefetch 55.2 at 2). One thread reads 45.6.
Every width from 2 to 32 is within 12% of the ceiling when spread; packed onto one CCD it loses 15–20% at 8 to 16 threads. The
3700X's ladder read 30.9 / 29.9 / 27.6 at 2 / 4 / 16, so the bounds below are not the 3700X's.

## a2. The roofs on one core (aikit `tools/roofline`, aikit `1945a06`)

FMA peak **155.2 GFLOP/s** (implies 4.85 GHz; 77.6 GMAC/s f32, 38.8 f64), measured. Int8 dot peak **154.2 GMAC/s**: VPMADDWD ymm
at 9.64 G instructions/s (~2 per cycle) by `int8peak.c` on this core, inline assembly, 12 independent chains; VPMADDUBSW reads the
same instruction rate (307.7 GMAC/s at 32 MACs each). The 3700X's was 69.0 (1.03 per cycle). Streaming read 44.0 GB/s.
**PASS, 52 rows, 20 laggards, 1 parked**; the full table is aikit `docs/bench-records/roofline-amd-ryzen-9-5900xt-16-core-processor-2026-12-01.md`
(written by the tool, carried in the aikit PR for this reading).

## a3. The decode token, per component

DECODE SPLIT (`GOINFER_DECODE_TIMING`) for ms; the walker's cost counters (`TestKS0_bytes`, 8 tokens) for bytes. Median of three
repeats of 24 tokens, fresh cache each. **ms at bound** = bytes ÷ 54.4 GB/s. **difference** = ms now − ms at bound, as a share of the
forward. The ffn's bytes are one operation in the counter (gate, up, activation and down together), so its row is whole; the
DECODE SPLIT's gate+up and down ms are listed beside it.

#### 0.5B, depth 128 (window 1): forward 11.80 ms/token (n=3, spread 1.017)
| component | ms now | MB/token | GB/s | ms at bound | difference | share of token |
|---|---:|---:|---:|---:|---:|---:|
| q/k/v | 1.06 | 14.1 | 13.3 | 0.26 | 0.80 | 6.8% |
| attn core | 1.11 | 3.4 | 3.1 | 0.06 | 1.05 | 8.9% |
| o | 1.24 | 10.9 | 8.8 | 0.20 | 1.04 | 8.8% |
| gate+up(+act) | 3.47 | — | — | — | — | — |
| down | 1.90 | — | — | — | — | — |
| head | 2.86 | 136.7 | 47.8 | 2.51 | 0.35 | 2.9% |
| residual+norms | 0.16 | 0.7 | 4.3 | 0.01 | 0.15 | 1.2% |
| ffn (gate+up+act+down) | 5.37 | 176.6 | 32.9 | 3.25 | 2.12 | 18.0% |

#### 0.5B, depth 3900 (window 1): forward 27.80 ms/token (n=3, spread 1.036)
| component | ms now | MB/token | GB/s | ms at bound | difference | share of token |
|---|---:|---:|---:|---:|---:|---:|
| q/k/v | 1.35 | 14.1 | 10.5 | 0.26 | 1.09 | 3.9% |
| attn core | 16.72 | 96.1 | 5.8 | 1.77 | 14.95 | 53.8% |
| o | 0.96 | 10.9 | 11.4 | 0.20 | 0.76 | 2.7% |
| gate+up(+act) | 3.67 | — | — | — | — | — |
| down | 2.05 | — | — | — | — | — |
| head | 2.89 | 136.7 | 47.3 | 2.51 | 0.38 | 1.4% |
| residual+norms | 0.18 | 0.7 | 3.9 | 0.01 | 0.17 | 0.6% |
| ffn (gate+up+act+down) | 5.70 | 176.6 | 31.0 | 3.25 | 2.45 | 8.8% |

#### 1.5B, depth 128 (window 1): forward 26.70 ms/token (n=3, spread 1.011)
| component | ms now | MB/token | GB/s | ms at bound | difference | share of token |
|---|---:|---:|---:|---:|---:|---:|
| q/k/v | 2.01 | 49.9 | 24.8 | 0.92 | 1.09 | 4.1% |
| attn core | 1.82 | 8.0 | 4.4 | 0.15 | 1.67 | 6.3% |
| o | 1.82 | 37.3 | 20.5 | 0.69 | 1.13 | 4.2% |
| gate+up(+act) | 10.61 | — | — | — | — | — |
| down | 5.28 | — | — | — | — | — |
| head | 4.90 | 234.0 | 47.8 | 4.30 | 0.60 | 2.2% |
| residual+norms | 0.24 | 1.4 | 5.8 | 0.03 | 0.21 | 0.8% |
| ffn (gate+up+act+down) | 15.92 | 650.5 | 40.9 | 11.96 | 3.96 | 14.8% |

#### 1.5B, depth 3900 (window 1): forward 49.60 ms/token (n=3, spread 1.002)
| component | ms now | MB/token | GB/s | ms at bound | difference | share of token |
|---|---:|---:|---:|---:|---:|---:|
| q/k/v | 2.12 | 49.9 | 23.6 | 0.92 | 1.20 | 2.4% |
| attn core | 24.38 | 224.3 | 9.2 | 4.12 | 20.26 | 40.8% |
| o | 1.63 | 37.3 | 22.9 | 0.69 | 0.94 | 1.9% |
| gate+up(+act) | 10.87 | — | — | — | — | — |
| down | 5.42 | — | — | — | — | — |
| head | 4.90 | 234.0 | 47.8 | 4.30 | 0.60 | 1.2% |
| residual+norms | 0.26 | 1.4 | 5.3 | 0.03 | 0.23 | 0.5% |
| ffn (gate+up+act+down) | 16.29 | 650.5 | 39.9 | 11.96 | 4.33 | 8.7% |

#### phi3-mini, depth 128 (window 1): forward 67.10 ms/token (n=3, spread 1.063 >1.05: RE-RUN)
| component | ms now | MB/token | GB/s | ms at bound | difference | share of token |
|---|---:|---:|---:|---:|---:|---:|
| q/k/v | 16.79 | 623.2 | 37.1 | 11.46 | 5.33 | 7.9% |
| attn core | 4.72 | 105.4 | 22.3 | 1.94 | 2.78 | 4.1% |
| o | 4.74 | 170.3 | 35.9 | 3.13 | 1.61 | 2.4% |
| gate+up(+act) | 21.52 | — | — | — | — | — |
| down | 14.09 | — | — | — | — | — |
| head | 2.11 | 98.6 | 46.7 | 1.81 | 0.30 | 0.4% |
| residual+norms | 0.42 | 3.2 | 7.5 | 0.06 | 0.36 | 0.5% |
| ffn (gate+up+act+down) | 35.61 | 1463.2 | 41.1 | 26.90 | 8.71 | 13.0% |

#### phi3-mini, depth 128 (window 2): forward 65.60 ms/token (n=3, spread 1.008)
| component | ms now | MB/token | GB/s | ms at bound | difference | share of token |
|---|---:|---:|---:|---:|---:|---:|
| q/k/v | 16.33 | 623.2 | 38.2 | 11.46 | 4.87 | 7.4% |
| attn core | 4.54 | 105.4 | 23.2 | 1.94 | 2.60 | 4.0% |
| o | 4.60 | 170.3 | 37.0 | 3.13 | 1.47 | 2.2% |
| gate+up(+act) | 21.24 | — | — | — | — | — |
| down | 13.88 | — | — | — | — | — |
| head | 2.11 | 98.6 | 46.7 | 1.81 | 0.30 | 0.5% |
| residual+norms | 0.39 | 3.2 | 8.1 | 0.06 | 0.33 | 0.5% |
| ffn (gate+up+act+down) | 35.12 | 1463.2 | 41.7 | 26.90 | 8.22 | 12.5% |

#### phi3-mini, depth 3900 (window 1): forward 157.70 ms/token (n=3, spread 1.012)
| component | ms now | MB/token | GB/s | ms at bound | difference | share of token |
|---|---:|---:|---:|---:|---:|---:|
| q/k/v | 16.74 | 623.2 | 37.2 | 11.46 | 5.28 | 3.4% |
| attn core | 95.03 | 3071.8 | 32.3 | 56.47 | 38.56 | 24.5% |
| o | 4.78 | 170.3 | 35.6 | 3.13 | 1.65 | 1.0% |
| gate+up(+act) | 21.65 | — | — | — | — | — |
| down | 14.11 | — | — | — | — | — |
| head | 2.12 | 98.6 | 46.5 | 1.81 | 0.31 | 0.2% |
| residual+norms | 0.44 | 3.2 | 7.2 | 0.06 | 0.38 | 0.2% |
| ffn (gate+up+act+down) | 35.78 | 1463.2 | 40.9 | 26.90 | 8.88 | 5.6% |

## a4. The prefill pass, per operation

`TestKS0_prefill`: wall time to the first token and the walker's per-operation cost counters over the batched pass (amendment 1), median
of three. "GB/s" is the counter's bytes over the operation's time and means little for a compute-bound operation: the batched
matmuls read their weights once per pass.

#### 0.5B, prefill K = 512: TTFT 2467 ms (n=3, spread 1.069), 208 tok/s
| operation | ms | share of TTFT | MB read | GB/s |
|---|---:|---:|---:|---:|
| ffn | 1507.1 | 61.1% | 221 | 0.1 |
| attention | 660.1 | 26.8% | 3272 | 5.0 |
| proj_qkv | 105.7 | 4.3% | 58 | 0.5 |
| proj_o | 41.0 | 1.7% | 55 | 1.3 |
| rope | 29.0 | 1.2% | 50 | 1.7 |
| norm | 18.6 | 0.8% | 88 | 4.7 |
| residual | 13.2 | 0.5% | 176 | 13.4 |
| lm_head | 3.6 | 0.1% | 137 | 38.5 |
| final_norm | 0.3 | 0.0% | 2 | 6.6 |
| embed | 0.3 | 0.0% | 0 | 1.8 |
| (outside the counted operations) | 22.9 | 0.9% | | |

#### 0.5B, prefill K = 3900: TTFT 33944 ms (n=3, spread 1.021), 115 tok/s
| operation | ms | share of TTFT | MB read | GB/s |
|---|---:|---:|---:|---:|
| ffn | 17922.0 | 52.8% | 688 | 0.0 |
| attention | 12943.0 | 38.1% | 187284 | 14.5 |
| proj_qkv | 1033.6 | 3.0% | 364 | 0.4 |
| proj_o | 973.5 | 2.9% | 357 | 0.4 |
| rope | 892.7 | 2.6% | 383 | 0.4 |
| norm | 192.2 | 0.6% | 671 | 3.5 |
| residual | 69.1 | 0.2% | 1342 | 19.4 |
| lm_head | 3.6 | 0.0% | 137 | 38.0 |
| final_norm | 2.1 | 0.0% | 14 | 6.6 |
| embed | 0.8 | 0.0% | 4 | 4.3 |
| (outside the counted operations) | 34.1 | 0.1% | | |

#### 1.5B, prefill K = 512: TTFT 6973 ms (n=3, spread 1.069), 73 tok/s
| operation | ms | share of TTFT | MB read | GB/s |
|---|---:|---:|---:|---:|
| ffn | 5782.6 | 82.9% | 738 | 0.1 |
| attention | 576.2 | 8.3% | 7619 | 13.2 |
| proj_qkv | 226.7 | 3.3% | 138 | 0.6 |
| proj_o | 158.4 | 2.3% | 125 | 0.8 |
| rope | 89.7 | 1.3% | 103 | 1.1 |
| norm | 35.4 | 0.5% | 177 | 5.0 |
| residual | 20.6 | 0.3% | 352 | 17.1 |
| lm_head | 5.5 | 0.1% | 234 | 42.8 |
| final_norm | 0.5 | 0.0% | 3 | 6.0 |
| embed | 0.3 | 0.0% | 1 | 2.3 |
| (outside the counted operations) | 31.2 | 0.4% | | |

#### 1.5B, prefill K = 3900: TTFT 64613 ms (n=3, spread 1.029), 60 tok/s
| operation | ms | share of TTFT | MB read | GB/s |
|---|---:|---:|---:|---:|
| ffn | 46152.0 | 71.4% | 1971 | 0.0 |
| attention | 12064.8 | 18.7% | 436884 | 36.2 |
| proj_o | 2421.8 | 3.7% | 745 | 0.3 |
| proj_qkv | 1993.1 | 3.1% | 770 | 0.4 |
| rope | 1604.9 | 2.5% | 783 | 0.5 |
| norm | 499.5 | 0.8% | 1343 | 2.7 |
| residual | 149.8 | 0.2% | 2684 | 17.9 |
| lm_head | 5.7 | 0.0% | 234 | 41.0 |
| final_norm | 5.1 | 0.0% | 24 | 4.7 |
| embed | 1.6 | 0.0% | 6 | 3.7 |
| (outside the counted operations) | 71.9 | 0.1% | | |

#### phi3-mini, prefill K = 512: TTFT 23966 ms (n=3, spread 1.035), 21 tok/s
| operation | ms | share of TTFT | MB read | GB/s |
|---|---:|---:|---:|---:|
| ffn | 14389.6 | 60.0% | 1664 | 0.1 |
| proj_qkv | 5509.2 | 23.0% | 824 | 0.1 |
| proj_o | 2093.0 | 8.7% | 371 | 0.2 |
| attention | 1518.8 | 6.3% | 103482 | 68.1 |
| rope | 296.4 | 1.2% | 403 | 1.4 |
| norm | 104.0 | 0.4% | 403 | 3.9 |
| residual | 43.3 | 0.2% | 805 | 18.6 |
| lm_head | 2.5 | 0.0% | 99 | 39.0 |
| final_norm | 1.1 | 0.0% | 6 | 5.6 |
| embed | 0.5 | 0.0% | 2 | 3.0 |
| (outside the counted operations) | 76.0 | 0.3% | | |

#### phi3-mini, prefill K = 3900: TTFT 200065 ms (n=3, spread 1.041), 19 tok/s
| operation | ms | share of TTFT | MB read | GB/s |
|---|---:|---:|---:|---:|
| ffn | 108513.2 | 54.2% | 4459 | 0.0 |
| proj_qkv | 42325.8 | 21.2% | 2779 | 0.1 |
| attention | 37899.2 | 18.9% | 5983882 | 157.9 |
| proj_o | 7307.0 | 3.7% | 1873 | 0.3 |
| rope | 1712.3 | 0.9% | 3067 | 1.8 |
| norm | 1259.0 | 0.6% | 3069 | 2.4 |
| residual | 374.9 | 0.2% | 6134 | 16.4 |
| final_norm | 30.4 | 0.0% | 48 | 1.6 |
| lm_head | 4.3 | 0.0% | 99 | 23.1 |
| embed | 2.7 | 0.0% | 12 | 4.5 |
| (outside the counted operations) | 398.1 | 0.2% | | |

## b. The fan-out widths (window 3, 09:50–11:04 PST)

`TestKS0_widthSweepLanes` (run under its earlier name `TestKS0_widthSweep`, the same code, at `5cdb2e0a2`): the DECODE SPLIT at
matmul widths 32, 24, 16, 12, 8, 4, 2, 1 and back, one loaded model, 24 tokens a width. Forward ms per token, the two readings at each
width (down, then up):

| width | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| 0.5B @128 | 32.3 / 32.6 | 20.3 / 20.0 | 13.9 / 13.8 | 12.3 / 12.3 | 11.9 / 11.9 | 11.9 / 11.6 | 11.6 / 11.8 | 11.8 / 12.0 |
| 1.5B @128 | 94.9 / 92.1 | 55.8 / 55.7 | 34.4 / 33.5 | 27.7 / 28.3 | **26.1 / 26.0** | 27.6 / 27.3 | 26.6 / 27.1 | 28.4 / 27.5 |
| phi3-mini @128 | 131.3 / 130.5 | 82.0 / 80.5 | 64.2 / 64.3 | 64.1 / 64.1 | **62.7 / 62.6** | 63.7 / 63.3 | 65.4 / 65.0 | 65.5 / 65.3 |
| 1.5B @3,900 | 257.4 / 218.9 | 98.2 / 84.1 | 49.6 / 49.9 | **48.6 / 48.7** | 48.8 / 48.9 | 49.6 / 49.7 | 49.2 / 49.0 | 50.3 / 49.6 |

Per lane, the best widths are 8 to 12 (q/k/v 4 on the 0.5B). One thread streams the 0.5B's gate+up at 7 GB/s and phi3-mini's q4k
projections at 18.6 GB/s. At 3,900 the 1.5B's attention core reads 20.1 ms at matmul width 4 and 24.6 at 32, though its own fan-out
is 6 in both. The 1.5B @3,900 cells re-prefill 3,900 tokens per width, which is why the window ran long.

**The attention fan-out cap** (amendments 1, 2; `TestKS0_attnWidth`, one prefill and 72 tokens a cap, one process a cap), 1.5B @3,900:

| cap | 6 | 8 | 12 | 16 | 24 | 32 | 32 | 24 | 16 | 12 | 8 | 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| forward ms | 49.7 | 49.8 | 41.0 | 41.3 | 41.1 | 41.2 | 41.1 | 41.1 | 41.3 | 41.1 | 49.5 | 49.7 |
| attention core ms | 24.46 | 24.68 | 16.02 | 16.24 | 16.14 | 16.17 | 16.17 | 16.11 | 16.19 | 16.14 | 24.40 | 24.46 |

The 1.5B has 12 query heads: caps 6 and 8 both leave two heads on a worker, 12 and up one. **1.21×** on the token.

Window 4 (13:03–13:58 PST, amendments 2 and 6), the same test:

| 0.5B (14 heads) cap | 6 | 7 | 14 | 16 | 16 | 14 | 7 | 6 |
|---|---|---|---|---|---|---|---|---|
| forward ms | 27.5 | 23.5 | 19.1 | 19.4 | 19.2 | 19.0 | 23.8 | 27.4 |
| attention core ms | 16.59 | 12.80 | 8.41 | 8.57 | 8.46 | 8.35 | 12.92 | 16.45 |

| phi3-mini (32 heads) cap, one reading each | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| forward ms | 158.9 | 151.1 | 148.2 | 144.7 | 145.0 | 141.1 |
| attention core ms | 96.39 | 89.05 | 86.63 | 83.25 | 83.71 | 79.76 |

One head per worker: **1.44×** on the 0.5B, **1.13×** on phi3-mini (whose core then reads 3.07 GB of f32 KV a token at ~38.5 GB/s).

## The SMT arm (amendment 3, 11:26–11:35 PST)

`TestKS0_prefill` at K = 512, GOMAXPROCS 32, 16, 16, 32, one process each, three passes; medians of six passes per setting:

| | TTFT at 32 | at 16 | ratio | ffn at 32 | at 16 |
|---|---:|---:|---:|---:|---:|
| 0.5B | 2,571 ms | 2,245 | 1.15× | 1,722 | 1,507 |
| 1.5B | 7,168 | 5,630 | 1.27× | 5,959 | 4,437 |

Every pass at 16 beat every pass at 32 for the same model. The clock reading beside it was not settled: `perf stat` read 228.2e9
cycles over 97.84 s of task-clock (2.33 GHz a busy-thread second, IPC 1.58), and the 1 s all-CPU frequency sampler gave too few
samples to say.

## Decode attention at depth, by profile (untimed)

`TestKS0_attnWidth` at cap 6, 72 tokens after a 3,900-token prefill, `-focus=runHeadRange` (the decode heads only), CPU over the
window: the 0.5B 6.35 s (QK 44%, the f64 softmax 36% of which `math.Exp` 1.37 s, AV 19%); the 1.5B 10.69 s (QK 53%, softmax 23%,
AV 24%). The 0.5B's 14 heads split 3/3/2/2/2/2 over 6 workers. A block profile at a 10 µs rate shows only idle pool waits.

## d. The before rows (served; amendments 4 and 5)

`bench_peer.py` and `bench_peer_prefill.py` from a clean worktree of goinfer `ca1a5a2b` (origin/main), goinfer built locally from it
(`d/d1/provenance.txt` has the binary's hash), Ollama 0.32.5 CPU-forced, llama.cpp `a37cc46` (CPU build), 3 runs a cell, the 2026-11-22
script's settle, eviction and swap void rule. No cell was void. d2's first attempt (15:30) was refused at 0 s by the harness's own
backend check (`BENCH_DEPTH_BACKEND` unset): nothing ran, its files are `d/d2-refused-1530/`, and the re-run (`run-d2fix.sh`) is `d/d2/`.

Decode, tok/s, median of three runs:

| model | depth | goinfer | Ollama | llama.cpp | ÷ Ollama | ÷ llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 128 | 90.8 | 99.2 | 118.7 | 0.92× | 0.77× |
| 1.5B | 128 | 37.1 | 43.2 | 47.7 | 0.86× | 0.78× |
| 7B | 128 | 10.2 | 10.9 | 11.2 | 0.94× | 0.91× |
| phi3-mini (`q4k`) | 128 | 15.0 | 19.7 | 20.4 | 0.76× | 0.73× |
| gpt-oss 20B (`int4`) | 128 | 17.1 | 18.6 | 19.1 | 0.92× | 0.90× |
| 0.5B | 3,900 | 37.4 | 74.5 | 85.3 | 0.50× | 0.44× |
| 1.5B | 3,900 | 20.1 | 34.9 | 38.7 | 0.58× | 0.52× |
| phi3-mini (`q4k`) | 3,900 | 6.1 | 11.4 | 11.8 | 0.54× | 0.52× |

gpt-oss 20B carries the 2026-11-22 note on harmony's header tokens: the ratio cancels, both absolute rates read about 5% high.

> **Do not quote the prefill table below** (added 2026-12-03). With CPU boost on, this machine's clock collapses to 0.7 to 0.8 GHz while goinfer, llama.cpp or Ollama reads a prompt, so both
> columns were very likely taken in that state. At a steady clock goinfer's first token is behind Ollama's at 512 and 3,900 tokens (0.27 to 0.73×): `docs/measurements/ks10-x86-peers-2026-12-03`.
> The llama.cpp decode rows above were taken with a build that has CUDA in it and the GPU visible.

Prefill, time to first token, median of three (Ollama only: the prefill harness drives no llama.cpp arm and has no phi3-mini entry):

| model | K | goinfer | Ollama | goinfer speed ÷ Ollama |
|---|---:|---:|---:|---:|
| 0.5B | 512 | 2.62 s | 5.13 s (spread 31%) | 1.96× |
| 0.5B | 3,900 | 34.8 s | 38.5 s | 1.10× |
| 1.5B | 512 | 7.44 s | 11.50 s | 1.55× |
| 1.5B | 3,900 | 67.6 s | 66.2 s | 0.98× |

Every ratio above is a 5900XT ratio; the 3700X's (2026-11-19/22) were 0.87–1.02× of Ollama and 0.81–0.93× of llama.cpp at depth 128.

## What the profile says about prefill (untimed, exclusive lock)

A CPU profile of the 0.5B's three K = 512 passes (8.7 s wall, 96.9 s CPU) puts **81.0%** of samples in `dotW4A8Tile4RowAVX2` (the
int4 tile), 84.3% under `w4a8TileRows`, 4.7% in `math.archExp` (the SiLU and the attention softmax), and 8.2% under
`attendTileFused`. At K = 3,900: 81.6%, 6.7% and 13.1%. `perf stat` over the K = 512 test reads IPC 1.63; 32% of L2 requests miss
L2, but demand fills from L3 are 0.14e9 against 1.08e9 L2 hits, and from DRAM 0.012e9. In place the tile does about 7 GMAC/s per
thread, against 30–34 GMAC/s on one quiet core in the census (`WeightMat.int4_M32`). Raw profiles: `profile/` beside the logs on
nobara (not committed: binary).
