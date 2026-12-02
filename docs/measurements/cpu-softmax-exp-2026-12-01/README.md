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

## Result, read 2026-12-01 20:00 PST: SHIP (all three decision cells pass)

**The run.** On nobara under the exclusive lock, ending 19:57 PST, by the box's owner session.
- A: goinfer `d69e301c5`. B: `a410d41bd` with aikit `e9274af`.
- **Pre-checks:** `TestKVF16_F1Exactness|TestKVRowPad_everyReaderBitIdentical|Parity` read 98 PASS and 0 FAIL on both binaries,
  with the same (empty) FAIL set.
- No void cells. Raw cells stay on the box (`~/goinfer-bench/ks/ks-attn/softexp-ab/`).

| id | comparison | median B ÷ A | pairs faster | range | A / B tok/s | peak RSS median A / B | bars | reading |
|---|---|---|---|---|---|---|---|---|
| S1 | 0.5B 3,900 | **1.143** | 10/10 | 1.130–1.150 | 36.10 / 41.23 | 0.736 / 0.737 GB | ≥ 1.05 | **PASS** |
| S2 | 1.5B 3,900 | **1.057** | 10/10 | 1.054–1.066 | 19.91 / 21.07 | 1.734 / 1.734 GB | ≥ 1.02 | **PASS** |
| S3 | Phi-3 mini 3,900 | **1.025** | 10/10 | 1.018–1.047 | 5.150 / 5.303 | 7.994 / 7.915 GB | ≥ 1.01 | **PASS** |
| R1 | 0.5B 128 | 1.019 | 9/10 | 1.000–1.031 | 83.64 / 85.20 | 0.540 / 0.539 GB | report | no short-context cost |
| C1 | 0.5B 3,900, A/A | 0.997 | 1/10 | 0.991–1.002 | 36.29 / 36.15 | 0.736 / 0.737 GB | 0.98–1.02 | in band |

**All four conditions hold on every decision cell:**
- bit-identical (the tests above);
- memory not higher;
- faster on 10/10 pairs;
- it replaces the scalar exp loop.

**Against the predictions.** S1 landed above its band (1.06–1.12), S2 inside its band (1.03–1.07), S3 inside its band (1.02–1.05).

**Ship path.** aikit `SoftmaxExpAcc64` goes to aikit main by PR, with its kernreg row, inventory, perfgate family and roofline census
row. Then a goinfer PR bumps aikit to the release that carries it and makes the one-line `softmaxRow` change.

**Context, not a condition.** These arms ran at that day's main decode fan-out (6 attention workers). A change to that fan-out
shipped the same evening, and with more workers the softmax's share of the wall changes. The gain on top of it is read again when
the goinfer PR is timed against the new main.

## The PR, and the re-read against main with KS5(a): registered 2026-12-01 22:11 PST, before any cell

**The PR.** It moves goinfer's aikit pin to v1.83.0, whose `SoftmaxExpAcc64` is the kernel B above ran (aikit `e9274af`; the
same code), and makes the one-line `softmaxRow` change.

**Why a re-read.** Main now carries KS5(a), one decode attention worker per head on x86 (merged 2026-12-01). With more workers the
softmax is a different share of the wall, so the gain on top of KS5(a) is read again. The ship decision above stands; this read is
a report.

**Cells.** The runner here.
- A = the decoder test binary of goinfer main `e0d8be6e0` (aikit v1.82.0).
- B = this PR's head (aikit v1.83.0).
- S1′ (0.5B), S2′ (1.5B) and S3′ (Phi-3), each at 3,900, 10 pairs each.

**Expected.** Faster on at least 9 of 10 pairs on each.
- A cell under that is reported with its number, and the CPU softmax's place after KS5(a) is re-priced in the campaign's task doc.
- It does not reverse the shipped change: the kernel is bit-identical, and it is never slower per call.

## The re-read against main with KS5(a), read 2026-12-02 13:16 PST: smaller; Phi-3 misses what was expected

Ryzen 9 5900XT, exclusive lock, 12:37 to 13:15 PST, 60 cells, none void. A is main `e0d8be6e0` (aikit v1.82.0), B is #1506's head
`482f62b2d` (aikit v1.83.0); both have one decode attention worker per head. Depth 3,900, 10 pairs each.

| id | median B ÷ A | pairs faster | range | A / B tok/s | peak RSS median A / B | expected: at least 9/10 |
|---|---|---|---|---|---|---|
| S1′ 0.5B | **1.054** | 10/10 | 1.034–1.068 | 51.55 / 54.21 | 0.736 / 0.735 GB | met |
| S2′ 1.5B | **1.027** | 10/10 | 1.025–1.035 | 24.02 / 24.71 | 1.733 / 1.732 GB | met |
| S3′ Phi-3 mini | **1.005** | 8/10 | 0.989–1.015 | 5.673 / 5.696 | 7.720 / 7.718 GB | **not met** |

- **The gain is smaller than the shipped reading's** (1.143, 1.057 and 1.025). The softmax runs inside each head's worker, so spreading
  the heads over more workers had already cut its share of the token's wall time.
- **On Phi-3 it is at the size of the pairs' own spread.** No speed is claimed for it on that model.
- **The change stays,** as registered: this read is a report, the kernel is bit-identical and memory is unchanged. What the softmax is
  worth on the current main is the table above, not the earlier one.

## arm64: the same exp in NEON, registered 2026-12-02 14:44 PST, before any timed decode cell

**The change.** aikit branch `ks-attn-softexp-arm64` (`ef059af`) gives `SoftmaxExpAcc64` a NEON kernel that replays arm64's `math.Exp`
(Go's `math/exp_arm64.s`). goinfer's code does not change; only its aikit pin would.
- **Bit-identity, M1 Pro:** mixed rows, every float32 in [-40, 0], and each exp's own f64 bits over 600,000 values in all four lanes.
- **Kernel speed:** one core of the M1 Pro, 1.78 against 6.15 ns a score, **3.46×** (10 pairs, 3.41 to 3.51; its line was 2.0×).

**Instrument.** `BenchmarkDecodeAtDepth/grouped_on` with `GOINFER_BENCH_FILL=1`, f32 KV, int4, 64 tokens a cell, one process a cell,
A B B A × 5 = 10 pairs a comparison, by `run_ab_darwin.py` here under the exclusive lock, on AC power.
- **A:** the decoder test binary (`-tags goinfer_testhooks`) of goinfer main `617e9f917` on aikit v1.84.0.
- **B:** the same goinfer commit with a `go.work` using `ef059af`, whose only difference from v1.84.0 is this kernel and its tests.
- **Box:** Apple M1 Pro, 16 GB, models on the internal SSD.

| id | comparison (B ÷ A) | depth | role | predicted median | bar |
|---|---|---|---|---|---|
| M1 | 0.5B | 3,900 | **decision** | 1.04–1.08 | **≥ 1.03** |
| M2 | 1.5B | 3,900 | **decision** | 1.02–1.04 | **≥ 1.01** |
| MR | 0.5B | 128 | report | ≈ 1.00 | ≥ 0.98 expected |
| MC | 0.5B, A ÷ A | 3,900 | control | 1.00 | 0.98–1.02, or the session is void |

**Where the predictions come from.** 4.37 ns saved a score over 1.31 M scores a token is 5.7 ms of one core, 1.0 to 1.2 ms of wall
over six workers. Two-token smoke runs of B alone (not graded) read 16.3 and 31.6 ms a token.

**Bars.** Each decision cell is faster on at least 9 of 10 pairs and clears its median bar; B's median peak footprint is not above A's
by more than 1%. Fixed N, no early stop.
- **Both pass:** the kernel goes to aikit by PR, then a release and goinfer's pin.
- **One passes:** reported with both numbers; the maintainer decides.
- **Neither passes:** recorded with its numbers and not shipped.

**Cost.** 80 cells of about 3 seconds plus a 4-second gate each, about 10 to 15 minutes; the runner stops itself at 30.

### arm64 result, read 2026-12-02 14:59 PST: both decision cells pass

Apple M1 Pro, AC power, exclusive lock, 14:52 to 14:59 PST, 80 cells, none void. Arms and runner as registered.

| id | comparison | median B ÷ A | pairs faster | range | A / B tok/s | peak footprint median A / B | bar | reading |
|---|---|---|---|---|---|---|---|---|
| M1 | 0.5B 3,900 | **1.076** | 10/10 | 1.042–1.103 | 55.62 / 59.67 | 0.725 / 0.725 GB | ≥ 1.03 | **PASS** |
| M2 | 1.5B 3,900 | **1.040** | 10/10 | 1.026–1.050 | 30.55 / 31.76 | 1.746 / 1.746 GB | ≥ 1.01 | **PASS** |
| MR | 0.5B 128 | 1.013 | 9/10 | 0.969–1.020 | 115.3 / 116.4 | 0.525 / 0.525 GB | ≥ 0.98 expected | no short-context cost |
| MC | 0.5B 3,900, A ÷ A | 1.006 | 7/10 | 0.997–1.026 | 55.83 / 56.35 | 0.725 / 0.725 GB | 0.98–1.02 | in band |

- **Against the predictions:** both medians are inside their bands (1.04–1.08 and 1.02–1.04). The mean rates put the saving at about
  1.2 ms a token on each model, the top of the 1.0 to 1.2 ms priced.
- **Bit-identity in goinfer, arm64:** the decoder's golden, parity and KV tests read the same outcomes on both binaries (74 pass, 0 fail,
  36 skip), and the kernel fingerprint table's tests pass unchanged with the kernel in.
- **Not measured:** Phi-3 on this box, and prefill.
- **Next:** the kernel goes to aikit by PR. goinfer gets it when an aikit release carries it and the pin moves.
