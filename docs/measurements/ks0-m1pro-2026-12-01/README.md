# KS0 on the Apple M1 Pro: CPU decode and prefill attribution, read ladder, width sweep (2026-12-01)

The M1 Pro half of the CPU kernel-speed pricing (KS0): per component of a CPU decode token and of a CPU prefill pass, its ms now,
its bytes and GB/s, and its distance from a measured bound. A ranking instrument: no change is graded here.

**Provenance.** Apple M1 Pro (6 performance + 2 efficiency cores), 16 GB, macOS 26.7.3 (25G342), AC power, no thermal warning at
any cell. goinfer `8cd5da60a` (main with `decoder/ks0_attribution_test.go` and `scripts/readbw_arm64.c`), aikit v1.82.0, Go 1.27.0.
Models from `~/models` on the internal SSD: qwen2.5-coder 0.5B and 1.5B instruct q4_K_M at `int4`, Phi-3-mini-4k-instruct q4 at
`q4k` (the quants `scripts/bench_peer.py` serves them at). Greedy. 2026-12-01, 09:09 to 10:08 PST, each window under the box's
exclusive timing lock. Each cell started behind `gate.py`: all CPUs at most 10% busy over 3 s (it read 7.2 to 9.8%), AC power, no
thermal warning; the 1-minute load average is printed beside it and was not the gate.

**Files.** `window1.sh` (the read ladder, then aikit `tools/roofline`), `window2.sh` (`TestKS0_attribution` per model: prompts of 128,
512 and 3,900 tokens, 3 repeats x 24 decode tokens), `window3.sh` (`TestKS0_widthSweep`: widths 8, 6, 4, 2, 1, 1, 2, 4, 6, 8 at depth
128 on the three models and at 3,900 on the 1.5B). `agg.py` prints the medians from a window 2 log. `w1-20261201-0841.log` is an
earlier window 1 that was void at its gate (15.1% busy).

**Readings.**
- Read ladder (`readbw_arm64`, 2 GiB, median of 7): 49.3 / 88.8 / 98.0 / 90.9 / 92.4 / 95.2 / **108.9** / 100.9 GB/s at 1 to 8
  threads (performance cores first); 47.7 / 44.5 at 1 and 2 threads on the efficiency cores alone.
- aikit's roofline census: INCONCLUSIVE by its own registration (the `bytes.IndexByte` streaming probe read 59.3 GB/s streamed and
  64.8 at 32 KiB, under the 2x cross-check). Its f32 FMA (101.1 GFLOP/s) and SDOT (204.8 GMAC/s) roofs passed.
- Decode forward, ms per token at depth 128 / 3,900: 0.5B 8.80 / 18.62, 1.5B 19.48 / 33.31; phi3-mini 280.7 at 128.
- The largest gaps to the bound: phi3-mini at q4k (its projections are compute-bound, scaling linearly with threads, and its
  prefill runs token by token at about 265 ms a token); the attention core at depth 3,900 (46 to 55% of the Qwens' tokens); the
  Qwens' decode MLP matmuls (23 to 28% at depth 128). On the 0.5B the q/k/v and o projections take the same time at every width.
- Not read: phi3-mini at depth 3,900 (goinfer caps its context at 2,777 tokens on this machine so its KV fits; the cell was stopped).
  Owed by the 5% spread rule, one re-run each: 1.5B decode at 128, 0.5B and phi3-mini at 512, and the 1.5B width sweeps.

## The before rows (d) and the re-runs, same day

**Superseded as this machine's standing** by [the 2026-12-03 run](../ks0-m1pro-peers-2026-12-03/README.md). Ollama's decode rate differed
between the two sessions by up to a half at the same version, so the Ollama ratios below hold for this session only.

**d, 13:45 to 14:13 PST**, goinfer `3b07842d1` `cmd/serve` (CPU), llama.cpp `a37cc46` built on this machine with
`GGML_METAL=OFF` (Accelerate BLAS, `-mcpu=native+dotprod+noi8mm`, served `-ngl 0`), Ollama 0.32.5 (`num_gpu 0`), through
`scripts/bench_peer.py` (decode) and `scripts/bench_peer_prefill.py` (prefill, against Ollama only: the harness has no llama.cpp
arm). Files under `d/`; `dwindow.sh` and `d-launch.sh` ran them (the launcher waited for the machine to go quiet: macOS photo
analysis held it at about three cores from about 12:36). Medians of the harness's two runs, tok/s:

| CPU decode | goinfer | llama.cpp | Ollama | goinfer / llama.cpp | goinfer / Ollama |
|---|---|---|---|---|---|
| 0.5B @128 | 121.6 | 160.2 | 148.1 | 0.76 | 0.82 |
| 1.5B @128 | 55.8 | 81.8 | 48.7 | 0.68 | 1.15 |
| 1.5B @3,900 | 30.2 | 57.9 | 38.8 | 0.52 | 0.78 |
| phi3-mini @128 | 3.6 | 36.9 | 27.8 | 0.10 | 0.13 |

CPU prefill, 1.5B (TTFT tok/s): K = 512 goinfer 246.1, Ollama 218.0; K = 3,900 goinfer 158.2, Ollama 115.2.

**Re-runs, 14:19 to 14:35 PST** (`rerun.sh`, `rerun-20261201.log`): 0.5B decode at 512 read 10.80 ms/token (spread 1.021), 1.5B at
128 read 19.48 (1.071; the first repeat of a fresh load is slow), phi3-mini at 512 read 294 (1.004). The 1.5B width sweeps' two
passes now agree within 4%; the best width is 8 at both depths, and the 1.5B's q/k/v projection takes the same time at every width.
