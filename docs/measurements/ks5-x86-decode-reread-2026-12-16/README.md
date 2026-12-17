# KS5 (a) and (b) on current main: in-process A/B re-read (2026-12-16)

## What is run, and the bars (from the registration, before any cell)

The arms and bars are KS5's own (the CPU-kernel task doc, § "KS5: x86 decode", registered 2026-12-01, in the private notes); nothing
is changed here, and nothing in this run measures a code change: it re-reads both on current main.

- **(a)(1), the attention fan-out: one decode worker per head** (`DecodeAttnOneHeadPerWorker`, on main since 2026-12-01,
  `docs/measurements/ks5a-decode-attn-heads-2026-12-01`). `decoder/cpu_roofline_ab_test.go:TestCPURoofline_decodeAttnHeadsAB` with
  `KS5_CELLS=1.5B@3900`: the default (ON) against `MaxAttnWorkers` = 6 (OFF), 5 interleaved pairs in one process, 24 greedy tokens
  after a fresh prefill, forward ms per token. **Bar (the 1.5B @3,900 cell):** ships at a paired median of 1.10× or more; parks between
  1.02× and 1.10×; dies under 0.99×.
- **(b)(1), the matmul fan-out width: the in-process kill arm** ("in-process ABBA of width 12 against 0, 5 pairs,
  `linalg.SetParallelWidth` in one process"), at depth 128 on the 1.5B and phi3-mini. A local test, `TestKS5b_widthAB`, runs it through
  the same `cpuDecodeAB` harness (`docs/measurements/ks2-decode-ab-2026-12-16/local-test-only.patch`; not committed): width 12 (ON) against width 0 = `GOMAXPROCS` = 32 (OFF), the
  do-nothing arm. **Band (registered):** −0.7 to −1.6 ms a token on the 1.5B @128, −1.5 to −2.8 ms on phi3-mini @128. The registration's
  ship rule for a width default (1.03× on the prefill or the decode-3,900 cells of two of three models, no cell under 0.99×) needs cells
  this run does not take, so (b) is reported against its band and the 0.99× floor only.

The harness fails a pair whose two arms emit different greedy tokens (every arm here is bit-identical by contract). Each cell is one
process (`GOINFER_TEST_MEMLIMIT=off`, library default options: f32 KV, as the 2026-12-01 run), under the exclusive timing lock, started
at a 1-minute load of 8.0 or less. CPU boost is left as found and recorded.

## Result (22:08–22:31 PST, read 22:33)

Every pair's two arms emitted the same greedy tokens (the harness checks each pair), and all three cells PASS as tests.

**(a) One decode worker per head, 1.5B @3,900: paired median 1.058×, in the registered park band (1.02 to 1.10×).**

| pair | ON (one per head), ms a token | OFF (6 workers) | ON is n× faster |
|---:|---:|---:|---:|
| 0 | 51.52 | 55.26 | 1.072 |
| 1 | 52.35 | 53.34 | 1.019 |
| 2 | 51.28 | 54.99 | 1.072 |
| 3 | 52.36 | 55.40 | 1.058 |
| 4 | 52.40 | 55.45 | 1.058 |

ON is faster in 5 of 5 pairs, so the default is not in the "dies" band. It is not the 1.203× of 2026-12-01: this reading is
under the 1.10× ship bar. That run was on a different machine state (memory at 3,600 MT/s, aikit v1.82.0), so the two are not a drift
measurement. This one says what the default buys on the box as it is now.

**(b) Matmul width 12 against the default (32) at depth 128: faster on both models, by more than the registered band.**

| cell | width 12, ms a token (mean) | default | saved | paired median (min–max), 5 of 5 faster | band |
|---|---:|---:|---:|---|---|
| 1.5B @128 | 38.26 | 40.34 | 2.08 ms | **1.056×** (1.045–1.060) | −0.7 to −1.6 ms |
| phi3-mini @128 | 92.04 | 95.17 | 3.13 ms | **1.035×** (1.031–1.036) | −1.5 to −2.8 ms |

No cell is under the 0.99× floor. The registration's ship rule for a width default needs the prefill and decode-3,900 cells, which
this run does not take. **A width default is Francis's call, not this record's** (CPU-kernel task doc; owner rule on defaults).
`docs/measurements/ks9-ffn-ipc-2026-12-16`, from the same evening, has the prefill side: with boost on, width 32 runs the 1.5B's 512-token
prompt 9.4× slower than width 12.

## Validity and machine state

- AMD Ryzen 9 5900XT (16 cores, 32 threads), 64 GB at **2,133 MT/s** (the memory profile has been off since 2026-12-12; every KS
  record before that date ran at 3,600 MT/s), Linux 7.3.4, `amd-pstate-epp`, governor `powersave`, EPP `balance_performance`, power
  profile `balanced`, **CPU boost on**. goinfer `origin/main` `1a29efdd6`, aikit v2.2.4, Go 1.27.2; checkpoints from local NVMe.
- Each process started at a 1-minute load of 7.93 or less (`run-chain.sh` in `docs/measurements/ks2-decode-ab-2026-12-16`, `chain.log`
  there) with 59 GB available. Inside a process the cells follow each other, as on 2026-12-01; the load the process itself raised
  (its 3,900-token prefills) is not gated. No cell was void.
- A desktop session was logged in; the photo server's containers were running. Exclusive timing lock.
- Decode at 128 here is slower than on 2026-12-01 (1.5B: 40.3 against 26.1 ms a token at the default), across the memory change
  and with boost on. Ratios inside this run are paired; absolute times are not comparable across the two dates.

## Files

`ks5a-1.5B-3900.log`, `ks5b-1.5B-128.log`, `ks5b-phi3-128.log`. (b)'s local test is in `docs/measurements/ks2-decode-ab-2026-12-16/local-test-only.patch`.
