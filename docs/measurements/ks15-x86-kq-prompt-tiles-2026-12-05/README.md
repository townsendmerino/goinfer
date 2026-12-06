# Four prompt rows per weight decode: Q4_K and Q5_K on x86 (2026-12-05)

**Answer.** aikit v1.88.0 runs the batched (M ≥ 4) `Q4_K` and `Q5_K` products on amd64 through a four-row AVX2 tile. Each weight row is
decoded once for four prompt rows, where before it was decoded once per row. On this CPU phi3-mini at `q4k` reads a 512-token prompt **1.707×** as
fast as with aikit v1.87.0 (7.46 → 4.35 s), and a 3,900-token one 1.261× as fast. Peak memory is level, and every output is the one-row
kernel's bits. With aikit v1.87.0's quantizer change ([`ks14-x86-quantizer-rows-2026-12-05`](../ks14-x86-quantizer-rows-2026-12-05/README.md)),
phi3-mini's 512-token first token on this machine went from 11.0 s to 4.35 s in one day.

**Why.** The KS13 profile ([`ks13-x86-peers-2026-12-04`](../ks13-x86-peers-2026-12-04/README.md)) put the one-row `Q4_K`, `Q5_K` and `Q6_K`
dots at 93% of phi3-mini's CPU time in a 512-token prompt. Each (row, column) re-decoded the weight row and re-read the activation row from L3.

**Setup.** AMD Ryzen 9 5900XT, CPU boost off (3.3 GHz ceiling), exclusive timing lock. Registered before any timing as KS15 (design and
amendment 1) in the CPU kernel-speed task doc, with KS12's validity rules.

**Kernel (kill arm), 07:10 PST.** aikit `0bd07ac`'s `BenchmarkQ4KTile`, K = 3,072, N = 2,048, one process a cell. All 24 cells valid.

| cell | A | tile | tile ÷ A, each pair | median | rule |
|---|---:|---:|---|---:|---|
| one core, M = 512 (A = one-row dots) | 28.0 GMAC/s | 45.9 | 1.637 1.635 1.627 1.640 | **1.636** | kill under 1.5: survives |
| one core, M = 32 | 28.7 | 46.1 | 1.606 1.602 1.606 1.651 | 1.606 | reported |
| 16 workers, M = 512 (A = tile without L2 panels) | 349.6 | 414.4 | 1.398 1.142 1.037 1.212 | 1.177 | panels' kill under 1.05: survive |

**In goinfer (ship rule), 09:28 to 09:45 PST.** goinfer `a9f0b0c29`, `TestKS0_attribution`, one process a cell, A B B A. A = aikit `0dff79c`
(v1.87.0's code), B = `e1005ab` (the Q4_K and Q5_K tiles, merged as #114). All 24 cells valid.

| model | prompt | first token A | first token B | A ÷ B, each pair | median | peak memory A, B (MiB) |
|---|---:|---:|---:|---|---:|---|
| phi3-mini | 512 | 7.46 s | 4.35 s | 1.404 1.691 1.679 1.734 1.741 1.739 1.654 1.719 1.695 1.728 | **1.707** | 2,880, 2,878 |
| phi3-mini | 3,900 | 61.4 s | 48.7 s | 1.240 1.281 | 1.261 | 5,748, 5,736 |

**Rule, written before the run:** ship if at least 9 of 10 pairs at 512 are faster, peak memory is not higher, and the kernel fingerprints are
unchanged. Band 1.3 to 1.8× at 512, 1.15 to 1.5× at 3,900. It ships, inside both bands. Another session ran a build and a header scan outside the
lock during cells 1 to 4. Every cell passed its start gate, and dropping pairs 1 and 2 leaves the median at 1.71.

**Release note and its A/B.** aikit v1.88.0's perfgate failed on 10 shapes. The largest was the per-row W8A8 batch, `MatmulBTW8A8Batch_prefill`, +8 to +15%. All
were on code this release does not change: in both builds the 25 functions behind those shapes have the same size and the same instructions, and only their
placement in the binary moved. Before deciding, the owner asked for the same comparison in a model (`int8-ab/`, 13:03 to 13:09 PST, registered
before the run). Qwen2.5-Coder-1.5B at `int8` sends its qkv and gate-up projections through that batch. Against v1.87.0, at 512 tokens, the first
token was 5,491 → 5,451 ms: median ratio B ÷ A 0.989, 3 of 10 pairs slower. "Shows" needed at least 1.02 with 8 of 10 slower. It was released on
a perfgate exception by the owner's decision; the evidence is in aikit's CHANGELOG for 1.88.0.

**Files.** `kill/`: `kill.sh` ran the kernel cells, and `grade.py` read them into `grade.txt`. `goinfer/`: `window.sh` waited for the boost switch and
ran `run.sh` under the lock, and `run.sh` ran each cell through `cell.py`. `int8-ab/` has the same shape, with its own `cell.py`, which adds the `int8` model. Each
folder's `cells.jsonl` has every run, and `grade.txt` is its grader's output. Paths in the scripts are ks-lead's working folders on nobara.
