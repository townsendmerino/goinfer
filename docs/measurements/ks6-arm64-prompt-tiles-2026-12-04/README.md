# arm64 prompt tiles for Q4_K and per-32 int8 weights, Apple M1 Pro (2026-12-04)

**Question:** do four-row by two-column NEON tiles (aikit `ks6-arm64-prompt-tiles`, `34681dc`) speed phi3-mini's prompt at `q4k` on arm64? The
prompt's matrix products used to call a one-row dot for every (row, column). Ship rule: aikit's (bit-identical, at least 9 of 10 timed pairs
faster, memory not higher, replaces code), with the bands, kill line and checks registered before the code and the timing.

**Provenance.** Apple M1 Pro (6 performance + 2 efficiency cores), 16 GB, AC power, no thermal warning. 2026-12-04, 21:29:28 to 21:50:41 PST, the
machine's exclusive timing lock. Every cell started at or under 10% busy over 3 s (4.8 to 8.7%). A = aikit v1.86.1 (`0d9d86a`), B = `34681dc`. goinfer
`b70b4a67d`, `TestKS0_attribution`, one process an arm, built with go1.27.4. Phi-3-mini-4k-instruct q4 GGUF at `q4k` from `~/models` on the internal
SSD. Greedy.

## Result

| | A | B | A / B | pairs |
|---|---:|---:|---|---|
| Q4_K matmul, one core, M = 512 (gate+up shape) | 12.2 GMAC/s | 91.5 | 7.47x | 4 of 4 |
| per-32 int8 matmul, one core, M = 512 (q/k/v shape) | 15.9 GMAC/s | 136.8 | 8.60x | 4 of 4 |
| phi3-mini first token, 128 tokens | 6.05 s | 1.02 s | 5.92x | 10 of 10 |
| phi3-mini first token, 512 tokens | 24.76 s | 4.33 s | 5.75x | 10 of 10 |
| phi3-mini first token, 3,900 tokens | 215.5 s | 57.2 s | 3.77x | 2 of 2 |
| decode at 128 / 512, ms a token | 76.2 / 85.0 | 72.2 / 80.4 | 0.999 / 1.001 (median pair) | |
| maximum resident size, 512 / 3,900 | 4,987 / 6,065 MiB | 4,986 / 5,979 | 1.000 / 1.015 | |
| peak footprint, 512 | 3,186 MiB | 3,271 | 0.973 | B higher in 10 of 10 |

- **Bits:** both matmuls equal the scalar oracles bit for bit (aikit `TestQ4KTile_matmulBitIdentical`, `TestI8Tile_matmulBitIdentical`), and goinfer's 76
  arm64 kernel fingerprints match with the branch linked.
- **Not explained:** decode right after the 3,900-token prompt read 180/181 ms a token in A and 257/198 in B, every lane together, though decode runs the
  same M = 1 code in both arms. Peak footprint is 85 MiB higher at 512 tokens while maximum resident size is level, and the new code's scratch is
  4·K bytes. Neither is tested here. A rerun at `a932c0499`
  ([`phi3-decode-after-long-prompt-2026-12-11`](../phi3-decode-after-long-prompt-2026-12-11/README.md)) read that decode at 160 to 168
  ms a token in 26 runs, none of them valid under its registered rule; the 257 ms reading did not recur in them.

**Files.** `window.sh` ran it, `gate.py` is the busy gate, `t4_kill_bench_test.go.txt` is the kill arm's benchmark (built into both arms with
`go test -overlay`), `grade.py` grades it (`grade.txt`), `kill.txt` and `window.log.gz` are the raw output.
