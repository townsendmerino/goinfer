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
  the same `cpuDecodeAB` harness (`ks5b-width.patch` here; not committed): width 12 (ON) against width 0 = `GOMAXPROCS` = 32 (OFF), the
  do-nothing arm. **Band (registered):** −0.7 to −1.6 ms a token on the 1.5B @128, −1.5 to −2.8 ms on phi3-mini @128. The registration's
  ship rule for a width default (1.03× on the prefill or the decode-3,900 cells of two of three models, no cell under 0.99×) needs cells
  this run does not take, so (b) is reported against its band and the 0.99× floor only.

The harness fails a pair whose two arms emit different greedy tokens (every arm here is bit-identical by contract). Each cell is one
process (`GOINFER_TEST_MEMLIMIT=off`, library default options: f32 KV, as the 2026-12-01 run), under the exclusive timing lock, started
at a 1-minute load of 8.0 or less. CPU boost is left as found and recorded.
