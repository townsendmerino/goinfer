# arm64 SDOT kernels for Q4_K and per-32 W8A8: phi3-mini on an Apple M1 Pro (2026-12-01 and 02)

Evidence for aikit #95. The kernels are bit-identical to the Go loops they replace.

**Provenance.** Apple M1 Pro (6 performance + 2 efficiency cores), 16 GB, macOS 26.7.3, AC power. goinfer `1d8cd2dce`,
`decoder/ks0_attribution_test.go:TestKS0_attribution`, CPU, Phi-3-mini-4k-instruct q4_K_M at `q4k` from the internal SSD, depth 128,
24 greedy tokens, each arm its own process, under the exclusive timing lock. Every arm started with all CPUs at most 10% busy over
3 s. A is aikit v1.82.0.

**Ship rule, 10 pairs** (B = aikit `f2132ca`; `ship10b-20261201.log` pairs 1 and 2, `ship8-20261202.log` pairs 3 to 10), forward ms
per token: A median 276.3 (274.8 to 323.2), B median 68.2 (67.9 to 69.3); 10 of 10 pairs faster, median ratio 4.05x. Time to first
token at 128 prompt tokens, median of pairs 3 to 10: 33.3 s to 6.0 s.

- `ship10-20261201.log` is a first attempt that was void at its first arm. `ship10b` was stopped by hand after two pairs, when the
  machine came into use; pairs 3 to 10 ran the next morning with the same binaries.
- Pair 3's A arm (323.2) overlapped a `git merge` on the same machine. Without that pair the ratio's range is 4.00x to 4.25x.

**The steps before it.** `t0-killarm` (Q4_K kernel, one core, streamed: 87.3 to 18.9 ms, 4.6x); `t0-component` (Q4_K alone: forward
about 277 to 168 ms, short of its pre-stated 60 to 120); `t0b` (native Q5_K and Q6_K kernels: 6.4x and 11.7x on one core, no effect
here, because arm64 widens those tensors to int8 at load; parked); `t0c1` (the per-32 W8A8 kernel added: about 70 ms).
