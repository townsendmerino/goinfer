# The SwiGLU activation's arm64 kernel: one core, CPU decode, and the amd64 check (2026-12-02)

Evidence for aikit #98 (`elem.SwiGLUAcc64`) and for goinfer's decode calling it. The kernel is bit-identical to the loop it replaces.

**Provenance.** Apple M1 Pro (6 performance + 2 efficiency cores), 16 GB, macOS 26.7.3, AC power; qwen2.5-coder 0.5B and 1.5B q4_K_M at
`int4` from the internal SSD. `decoder/ks0_attribution_test.go:TestKS0_attribution`, CPU, greedy, depth 128, 4 repeats of 64 tokens a
process with the first dropped, under the exclusive timing lock. Each block started with all CPUs at most 10% busy over 3 s.

**One core** (`t1-killarm`): aikit `86230c4`, `BenchmarkSwiGLUAcc64`, 4,864 elements. Scalar 7.15 ns an element, kernel 1.74; median pair
ratio 4.11x, 6 of 6 pairs.

**CPU decode** (`t1-component`, 13:06 to 13:12 PST): A = goinfer `4f441fc29` (aikit v1.84.0), B = goinfer `90e8dcec3` with aikit `86230c4`,
C = B with the activation fan-out off. Medians of 10 processes an arm, ms per token:

| | A forward | B forward | C forward | A / B, 10 pairs | activation lane, A to B |
|---|---|---|---|---|---|
| 0.5B | 8.64 | 8.07 | (never fans out) | 1.071x, 10 of 10 | 0.80 to 0.24 |
| 1.5B | 18.45 | 17.53 | 17.70 | 1.050x, 10 of 10 | 1.28 to 0.51 |

C beat B in 3 of 10 pairs, so the fan-out stays on.

**amd64 check** (`t1-amd64-run`, 13:40 to 14:06 PST): Ryzen 9 5900XT, where the same scalar loop moves from goinfer into aikit. A = goinfer
`617e9f919` (aikit v1.84.0), B = goinfer `a6bf583e6` with aikit `943a125`; every block started at a 1-minute load under 1.0. Median A/B forward
ratio 0.994 on the 0.5B and 0.999 on the 1.5B, 10 pairs each, against a bar of 0.99 fixed beforehand.

**Not measured:** prefill on either machine (the batched pass calls the kernel since goinfer `bbeb32ef3`, after these runs), and depth 3,900.
`grade.py <log>` prints the medians and pair ratios.
