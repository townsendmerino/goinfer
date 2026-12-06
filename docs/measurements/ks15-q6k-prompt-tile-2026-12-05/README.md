# The Q6_K prompt tile on x86 (2026-12-05)

**Answer.** aikit v1.90.0 gives the batched (M ≥ 4) `Q6_K` product on amd64 the four-row AVX2 tile that `Q4_K` and `Q5_K` got in v1.88.0
([`ks15-x86-kq-prompt-tiles-2026-12-05`](../ks15-x86-kq-prompt-tiles-2026-12-05/README.md)). On this CPU phi3-mini at `q4k`, which keeps half its
`ffn_down` in `Q6_K`, reads a 512-token prompt **1.045×** as fast as with v1.88.0's code (4,335 → 4,160 ms, 10 of 10 pairs) and a 3,900-token one 1.035× as fast.
Peak memory is level, and every output is the one-row kernel's bits.

**Design.** A `Q6_K` group's codes are `u − 32`. `VPSIGNB` moves each code's sign onto the activation, and `VPMADDUBSW` multiplies by |q| ≤ 32, so four products still add as
int16 (at most 32,512) with no per-row correction and no added scratch. The f32 sequence and epilogue are `dotQ6KAVX2`'s.

**Setup.** AMD Ryzen 9 5900XT, CPU boost off (3.3 GHz ceiling), exclusive timing lock. Registered before any timing as KS15 amendment 2 in the CPU kernel-speed task doc, with
KS12's validity rules.

**Kernel (kill arm), ended 11:56 PST.** aikit `c059172`'s `BenchmarkQ6KTile` on one core, one process a cell. All 16 cells are valid.

| cell | one-row dots | tile | tile ÷ one-row, each pair | median | rule |
|---|---:|---:|---|---:|---|
| M = 512 | 20.5 GMAC/s | 28.3 | 1.383 1.381 1.380 1.383 | **1.382** | kill under 1.25, band 1.35 to 2.0: survives |
| M = 32 | 20.9 | 28.3 | 1.354 1.366 1.351 1.348 | 1.352 | reported |

**In goinfer (ship rule), 11:57 to 12:07 PST.** goinfer `a9f0b0c29` built with `-tags goinfer_testhooks`, `TestKS0_attribution`, one process a cell, A B B A.
A = aikit `5a0a60f` (the Q4_K and Q5_K tiles), B = `c059172` (plus the Q6_K tile). All 24 cells are valid.

| model | prompt | first token A | first token B | A ÷ B, each pair | median | peak memory A, B (MiB) |
|---|---:|---:|---:|---|---:|---|
| phi3-mini | 512 | 4,335 ms | 4,160 ms | 1.049 1.051 1.018 1.041 1.056 1.069 1.032 1.038 1.055 1.018 | **1.045** | 2,879, 2,880 |
| phi3-mini | 3,900 | 47.1 s | 45.5 s | 1.018 1.052 | 1.035 | 5,738, 5,736 |

**Rule, written before the run:** ship if at least 9 of 10 pairs at 512 are faster and peak memory is not higher, with a band of 1.03 to 1.10×. It ships at 10 of 10 and 1.045×.
An earlier attempt in the same window used binaries built without the test-hooks tag, which voided every cell ("no tests to run"). It is not part of these tables.

**Files.** `kill/`: `kill.sh` ran the kernel cells, and `killgrade.py` read them into `grade.txt`. `goinfer/`: `run.sh` and `rerun.sh` ran the cells (`rerun.log` is the run's log),
and `grade.py` read `cells.jsonl` into `grade.txt`. Paths in the scripts are ks-lead's working folders on nobara.
