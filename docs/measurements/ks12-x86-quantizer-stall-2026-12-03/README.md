# The stalled activation quantizer, fixed: phi3-mini on x86 (2026-12-03)

**Answer.** aikit v1.86.1 removes a stall from the AVX2 activation quantizer, and phi3-mini at `Q4_K` on this CPU reads a prompt 1.66× (128 tokens), 1.37× (512) and 1.22× (3,900, one pair) as fast and decodes 1.08× as fast. The 1.5B at `int4` is unchanged. Results are the same bits.
The profile that found it is [`ks11-x86-prefill-idle-2026-12-03`](../ks11-x86-prefill-idle-2026-12-03/README.md).

**The fault.** `quantizeF32AVX2` moved three constants with legacy-encoded `MOVQ`s after writing YMM registers. Each one stalls on the dirty upper halves. The Q4_K, Q5_K and Q6_K products call the function once for every 32 values. The fix is the VEX form of the same three moves.

**Setup.** AMD Ryzen 9 5900XT, CPU boost off (3.3 GHz ceiling), 19:15 to 19:27 PST, exclusive timing lock, goinfer `2b6d96303` at its default 32 workers. A = aikit v1.86.0, B = the same goinfer with the fix in its workspace. One process a run of `TestKS0_attribution`, A B B A.

| model | prompt | first token A | first token B | A ÷ B, each pair | peak memory A, B (MiB) |
|---|---:|---:|---:|---|---|
| phi3-mini | 512 | 16.16 s | 11.77 s | 1.371, 1.363, 1.373, 1.407 | 2,859, 2,858 |
| phi3-mini | 128 | 3.07 s | 1.87 s | 1.675, 1.750, 1.473, 1.645 | 2,533, 2,547 |
| phi3-mini | 3,900 | 125.5 s | 102.5 s | 1.225 | 5,719, 5,715 |
| 1.5B | 512 | 1.923 s | 1.922 s | 1.001, 0.988, 1.000, 1.009 | 1,508, 1,507 |

phi3-mini decode at depth 128: 72.7 → 67.2 ms a token (1.080, 1.083, 1.081, 1.084).

**Rule, written before the run:** ship if every phi3-mini pair at 512 is at least 1.10× and the 1.5B's median at 512 is at least 0.97. Both hold. All 26 cells valid.

**The kernel alone:** 32 values 271.7 → 24.0 ns, 1,536 values 576 → 330 ns, 8,960 values 2,160 → 1,883 ns (one pinned thread, 6 runs an arm, interleaved).

The profile had put 7.8 s of the 512-token pass on the stalled setup. The fix saved 4.4 s.

**Files.** `a.sh` ran the cells through `cell.py`; `cells.jsonl` has every run and `grade.txt` is `grade.py a`'s output.
