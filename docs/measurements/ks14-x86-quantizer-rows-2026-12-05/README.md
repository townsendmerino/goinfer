# The activation quantizer split over the workers: phi3-mini on x86 (2026-12-05)

**Answer.** aikit v1.87.0 quantizes the activations of the `Q4_K`, `Q5_K` and `Q6_K` products (per 32 values), and takes the
`Q4_K`/`Q5_K` group sums, on the workspace's workers instead of the calling goroutine. On this CPU phi3-mini at `Q4_K` reads a 512-token
prompt 1.465× as fast and a 3,900-token one 1.149× as fast. The 1.5B at `int4` (per-row activations, untouched) is unchanged. Results are the
same bits: each row is computed whole by one worker.

**Why.** The profile in [`ks13-x86-peers-2026-12-04`](../ks13-x86-peers-2026-12-04/README.md) put that serial stretch at 22% of phi3-mini's
512-token pass. Every column fan-out waited on it.

**Setup.** AMD Ryzen 9 5900XT, CPU boost off (3.3 GHz ceiling), 06:48 to 07:04 PST, exclusive timing lock, goinfer `a9f0b0c29` at its default
workers. A = aikit `3e9fb3b` (main, with #104), B = aikit `0dff79c` (the row split, merged as #105 and released in v1.87.0). One process a
run of `TestKS0_attribution`, A B B A. Registered before the run as KS14 in the CPU kernel-speed task doc, with KS12's validity rules. All
32 cells valid.

| model | prompt | first token A | first token B | A ÷ B, each pair | median | peak memory A, B (MiB) |
|---|---:|---:|---:|---|---:|---|
| phi3-mini | 512 | 11.03 s | 7.47 s | 1.415 1.465 1.319 1.479 1.310 1.518 1.509 1.465 1.452 1.486 | 1.465 | 2,878, 2,878 |
| phi3-mini | 3,900 | 72.2 s | 62.8 s | 1.154 1.145 | 1.149 | 5,748, 5,746 |
| 1.5B | 512 | 1.805 s | 1.803 s | 1.000 0.996 1.005 1.006 | 1.003 | 1,556, 1,554 |

**Rule, written before the run:** ship if at least 9 of 10 phi3-mini pairs at 512 are faster and their median is at least 1.05×; kill
under 1.02×. It ships (10 of 10, 1.465×). The registered band, 1.10 to 1.28×, was missed in the good direction: its ceiling was the profile's
idle-CPU bound, and the serial stretch also held every other worker at each product.

**Release note.** aikit v1.87.0's perfgate failed on one shape (`QuantizeRowInt8/dispatched/K32`, +2.64%), on code this change does not
touch and whose placement in the binary moved. It was released on a perfgate exception by the owner's decision; the evidence is in aikit's
CHANGELOG for 1.87.0.

**Files.** `window.sh` waited for the boost switch and ran `run.sh` under the lock; `run.sh` ran the cells through `cell.py`. `cells.jsonl`
has every run, and `grade.txt` is `grade.py`'s output on it. `window.log` is the run's own log.
