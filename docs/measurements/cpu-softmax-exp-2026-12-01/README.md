# CPU decode softmax: math.Exp four lanes at a time (bit-identical speed change): registration, 2026-12-01 15:50 PST, before any timed run

**Why.** A decode profile at depth 3,900 on a Ryzen 9 5900XT (6 attention workers, f32 KV; the notes checkout's CPU kernel-speed
task doc, § "Lead 2: attention") put `kvAttend.softmaxRow` at 36% of decode attention CPU on Qwen2.5-Coder-0.5B and 23% on the
1.5B. Scalar `math.Exp`, one call a score, was about 60% of that.

**The change.** aikit `linalg/attn` `SoftmaxExpAcc64` (branch `ks-attn-softexp`) replays `math.Exp`'s FMA path (Go's
`math/exp_amd64.s`) four lanes at a time with the same IEEE operations in the same order. A block with a value outside [-708, 709]
after the shift goes through `math.Exp` itself. `softmaxRow`'s exp loop becomes one call. The sum is still added one exp at a time in
ascending order.
- **Bit-identity, amd64 (AVX2 host):** `TestSoftmaxExpAcc64_matchesMathExp` and `_exhaustiveFloat32Band` (every float32 in
  [-40, 0]) pass, and a planted unfused step fails the first. They also pass on Zen 3.
- **Bit-identity, end to end on amd64:** the decoder's parity, golden and decode-identity tests read the same outcomes on main
  (`d69e301c5`) and on this change (132 pass, 8 fail, 44 skip on both; the 8 are the test box's fixtures, failing on main too).
- **Bit-identity, arm64:** the forward goldens pass (33, 0 failed). There the Go loop runs unchanged.
- **Kernel speed:** one core on the 5900XT, 7.16 against 34.0 µs per 3,900-score row, **4.7× per element**.

**Instrument.** `BenchmarkDecodeAtDepth/grouped_on` with `GOINFER_BENCH_FILL=1`, f32 KV, 32 timed tokens a cell, one process a cell,
A B B A × 5 blocks = 10 pairs a comparison.
- **Runner:** `run_ab.py` here (cpu-kv-keytile-2026-12-01's without its ktile check), its void rule unchanged; `run-ab.sh` under the
  exclusive lock.
- **A:** the decoder test binary (`go test -tags goinfer_testhooks -c ./decoder/`) of goinfer main `d69e301c5` on aikit v1.82.0.
- **B:** the same of this branch, built with a `go.work` that uses aikit `ks-attn-softexp`.
- **Box:** nobara, Ryzen 9 5900XT, models from `~/models` on NVMe; int4 for the Qwen models, q4k for Phi-3.

| id | comparison (B ÷ A) | depth | role | predicted median |
|---|---|---|---|---|
| S1 | 0.5B | 3,900 | **decision** | 1.06–1.12 |
| S2 | 1.5B | 3,900 | **decision** | 1.03–1.07 |
| S3 | Phi-3 mini | 3,900 | **decision** | 1.02–1.05 |
| R1 | 0.5B | 128 | report (median ≥ 0.98 expected) | ≈ 1.00 |
| C1 | 0.5B, A ÷ A | 3,900 | control | 0.98–1.02 |

**Where the predictions come from.**
- 0.5B: the profile's `math.Exp` CPU (1.37 s over 72 tokens) is about 3.2 ms a token at 6 workers. Cutting it 4.7× saves about
  2.5 ms of a 27.8 ms token.
- 1.5B: about 2.5 ms of 49.6.
- Phi-3 was not profiled: 4.0 M exps a token at the microbench's 8.7 ns, over 6 workers, about 4.6 ms of 157.7.

**Bars, fixed now (the four-condition rule plus the campaign's band rule):**
- Each decision cell is faster on **≥ 9 of 10 pairs**.
- Its median clears the low edge of its band: S1 **≥ 1.05**, S2 **≥ 1.02**, S3 **≥ 1.01** (each band's low edge less a point,
  the predictions being arithmetic, not a measured split).
- Peak RSS median of B not above A's by more than 1% (the kernel allocates nothing).
- Bit-identical (above). It replaces code: the scalar exp loop goes.
- C1 outside 0.98–1.02 voids the session's readings.

**What each outcome means.**
- **All three pass:** it ships. aikit `SoftmaxExpAcc64` goes to aikit main with its kernreg row, regenerated inventory, perfgate
  family and roofline row, then a goinfer PR bumps aikit and makes the one-line change.
- **A cell faster on ≥ 9/10 pairs but under its band:** it does not ship on that cell's evidence ("wins its benchmark, not its
  component"); recorded with its number.
- **None pass:** into aikit perf-dead-ends with these numbers.

**Stopping rule:** fixed N, no early stop.

**Cost:** 100 cells, about 35–90 minutes with load settling.
