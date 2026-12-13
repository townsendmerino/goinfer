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

## Registration, 2026-12-12: a night window for decode after the 3,900-token prompt (PT7)

Written 2026-12-12 18:20 PST, before the first cell. It changes no code, default or threshold; its number may be quoted under "Not explained".

**Question.** Is decode right after the 3,900-token prompt slower in arm B than in arm A (257 and 198 against 180 and 181 ms a token in this
record's two pairs)? The rerun of 2026-12-11 (`docs/measurements/phi3-decode-after-long-prompt-2026-12-11/README.md`) had one arm and no valid
cell of 26. This run looks for no cause, and does not test the 85 MiB footprint reading at 512 tokens (its cells are at 3,900 only).

**Metric.** `SPLIT fwd` of `TestKS0_attribution`, ms a token over the 24 decode tokens after the 3,900-token prompt, one fresh process a cell,
`KS0_REPS=1`, greedy, `GOMAXPROCS` unset, the CPU engine, f32 cache, Phi-3-mini-4k-instruct q4 GGUF at `q4k` from the internal SSD.

**Arms.** No build: the test binaries of the two earlier runs, pinned by sha256 in `run-pt7-window.sh`. A and B are this record's arms (goinfer
`b70b4a67d`, go1.27.4; A links aikit v1.86.1, sha256 `b7fe888b…`; B links the tile branch, `34681dc` by this record, sha256 `29788ee6…`; the
binaries carry no commit stamp). T is the 2026-12-11 cell (goinfer `a932c0499`, whose Go code equals v0.27.0's; sha256 `315819fb…`).

**Design.** One night window on the Apple M1 Pro, 16 GB, desktop applications closed, under the night queue's exclusive timing lock. Blocks
alternate A B T and T B A. A pair is the A and B cells of one block, and it is valid when both are. The window stops at six valid pairs, after
12 blocks, or when 150 minutes have passed since the first cell's start (no cell starts after that), whichever is first.

**Validity, unchanged from 2026-12-11.** A cell starts only on AC power, when the busy gate passes (`gate.py`), the 1-minute load average is at
most 4.0 and reclaimable memory is at least 10,150 MiB (the registered term, not the 7,000 MiB of that day's deviation). A cell during which
the host's page-outs or swap-outs rose is void (that deviation's clause, as written). A cell whose load prints a capped context or no result is
void. Void cells are listed with their readings, never averaged; a void cell voids its pair, which is re-run as a new block. Before any cell
each binary's own plan is read on a 128-token prompt: a refusal or a capped context ends the attempt with nothing measured, and the queue
retries it. By day on 2026-12-12, applications open, the plan refused (7.91 GiB needed, 8.31 GiB available, budget 5.82 GiB).

**Rule** (`grade-pt7.py`), on the pairs' B / A:
- six valid pairs, B slower in at least five and the median B / A at least 1.10: **the gap reproduces**;
- six valid pairs and the median within 0.95 to 1.05: **no difference shown**, and "Not explained" says so with the six differences;
- six valid pairs, anything else: **parked**, the values quoted;
- fewer than six valid pairs: **not answered**, the valid values quoted; no valid cell at all: **the window was not valid, nothing concluded**.
- T: the 2026-12-11 rule unchanged, on its first six valid cells (all under 225 ms a token: the 257 ms reading did not recur at that commit).

**Cost.** A block is about 8 minutes (A 224 s by this record, B 73 s and T about 60 s by a day smoke cell and the 2026-12-11 cells, plus gate
waits): about 47 minutes for six valid blocks, about 95 for 12, at most 175 with the waits.
