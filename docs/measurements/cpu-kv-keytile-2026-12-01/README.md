# CPU KV key-tiled K (prototype): registration, 2026-12-01 10:14 PST, before any timed run

**Decision being tested.** Francis, 2026-12-01 (about 09:00 PST): a key-tiled CPU K cache as a prototype behind a test seam,
read only by single-token decode (every other K reader refuses it), then a trimmed A/B at depth 3,900 on the 0.5B, 1.5B and Phi-3
under the four-condition ship rule, as the row pad was. Adoption across every K reader is not approved; it returns to him with this
reading. The pricing and the one-core microbench are in the notes checkout's CPU kernel-speed task doc, § "Lead 2: attention"
(KS2, mechanism D).

**The change.** K is stored in tiles of `attn.KeyTileWidth` (16) positions, d-major inside a tile, so QK reads sixteen keys' d-th
elements as one line (aikit `linalg/attn` `MatmulQKAcc64Tiled`, branch `ks-attn-ktile`) instead of gathering them one at a time.
- **Arithmetic.** Each key's dot is the same f64 fold over ascending d. `TestMatmulQKAcc64Tiled_matchesRowLayout` (aikit) and
  `TestKVKeyTile_decodeBitIdentical` (goinfer, six tiny fixtures, regrowth and a rewind; arm64 and amd64) hold it bit-identical.
- **Cache layout.** V is unchanged, and the position count reads V. The grouped kernels are not taken on a tiled cache.
- **The seam.** `Architecture.KVKeyTile`, false by default; the benchmark sets it with `GOINFER_BENCH_KTILE=1` and reports
  `ktile`.

**Instrument.** `BenchmarkDecodeAtDepth/grouped_on` with `GOINFER_BENCH_FILL=1`, f32 KV, 32 timed tokens a cell, one process a cell,
A B B A × 5 blocks = 10 pairs a comparison.
- **Runner:** `run_ab.py` here, adapted from cpu-qk-multichain-2026-11-23's. Its void rule is unchanged: a start load over 8.0, or
  swap growth, makes a cell void; it is re-run in place and listed. Each cell also stops the run if its `ktile` does not match its
  arm.
- **Lock:** `run-ab.sh` here, under nobara's exclusive lock.
- **Binary:** one decoder test binary (`go test -tags goinfer_testhooks -c ./decoder/`) of goinfer branch `ks-attn-ktile`, built
  with a `go.work` that uses aikit branch `ks-attn-ktile`. Arm A keeps K in rows; arm B tiles it.
- **Box:** nobara, Ryzen 9 5900XT, models from `~/models` on NVMe. The weight quant is the earlier A/Bs': int4 for the Qwen models,
  q4k for Phi-3 (it runs as stored).

| id | comparison (B ÷ A) | depth | role |
|---|---|---|---|
| T1 | 0.5B, tiled ÷ rows | 3,900 | **decision** |
| T2 | 1.5B, tiled ÷ rows | 3,900 | **decision** |
| T3 | Phi-3 mini, tiled ÷ rows | 3,900 | **decision** |
| R1 | 0.5B, tiled ÷ rows | 128 | report: the tiled append at shallow depth |
| C1 | 0.5B, rows ÷ rows (A/A) | 3,900 | control |

**Bars, fixed now:**
- **Four-condition (per decision cell):**
  - faster on **≥ 9 of 10 pairs**;
  - peak RSS median of B **not above** A's by more than 1% (the tiles round K up to whole tiles: at most 15 rows a layer);
  - bit-identical (the tests above);
  - it replaces code: on adoption, the row read of K goes, and the seam with it.
- **The component's band** (the campaign's extra rule), each decision cell's median B ÷ A at or above the low edge of its
  predicted band:
  - T1 **≥ 1.06** (predicted 1.06–1.14, centre 1.10);
  - T2 **≥ 1.05** (1.05–1.13, centre 1.09);
  - T3 **≥ 1.02** (1.02–1.08, centre 1.05).
  - The bands come from the 6-worker QK/AV probe (QK 3.8 / 6.2 / 39.2 ms a token) and the microbench's 3.9× / 4.2× tiled
    speed-up, with Phi-3's QK floored by its 1.54 GB of K at the box's 54 GB/s.
- **R1** is reported; median ≥ 0.98 is expected.
- **C1** outside 0.98–1.02 voids the session's readings (the instrument moved), not the change.

**What each outcome means:**
- **All three decision cells pass both bars:** the reading goes to Francis for adoption, meaning a full implementation over every K
  reader, brought back before it is armed.
- **Some pass:** the per-model reading goes to him as it stands.
- **A cell faster on ≥ 9/10 pairs but under its band's low edge:** it does not count as a pass. It is the "wins its benchmark, not
  its component" case and is recorded with its number.
- **None pass:** KILL. The tiled K goes into aikit perf-dead-ends with these numbers, and the branches stay unmerged.

**Stopping rule:** fixed N, no early stop.

**Cost:** 100 cells. 3700X-era cells ran 10–40 s (Phi-3 the slowest, loading 2.3 GB and filling 3,900 positions), so about 40
minutes under the exclusive lock, by day, in one window from the box's owner.

**Grading:** `grade.py cells.tsv` per comparison: the pairs' median, pairs faster, range, mean tok/s and each arm's median peak
RSS.

## Prediction amended, 2026-12-01 11:38 PST, before the first timed cell (bars unchanged)

A decode profile at 3,900 read QK at 44% (0.5B) and 53% (1.5B) of decode attention CPU, against the 23–25% the cache-warm probe
gave. That moves the predicted centres to about 1.18–1.21 (T1) and 1.22–1.26 (T2), both upper ends: the microbench's tiled speed-up
is a resident rate. T3's band stands. The bars above did not change.

## Result, read 2026-12-01 12:20 PST: T1 and T2 PASS; T3 passes speed and fails the memory bar as registered

**The run.** On nobara under the exclusive lock, 11:38–12:13 PST, by the box's owner session.
- Binary: goinfer `2eae92ead` with aikit `875ef8c`, built through `go.work`.
- Bit-identity first, on Zen 3: `TestKVKeyTile_decodeBitIdentical` and `TestKVKeyTile_otherReadersRefuse` both PASS.
- 100 cells, none void, every cell's `ktile` matching its arm.
- Raw cells and logs stay on the box (`~/goinfer-bench/ks/ks-attn/keytile-ab/`).

| id | comparison | median B ÷ A | pairs faster | range | A / B tok/s | peak RSS median A / B | bars | reading |
|---|---|---|---|---|---|---|---|---|
| T1 | 0.5B 3,900, tiled ÷ rows | **1.153** | 10/10 | 1.138–1.166 | 36.42 / 42.04 | 0.737 / 0.732 GB | ≥ 1.06; RSS ≤ +1% | **PASS** |
| T2 | 1.5B 3,900 | **1.159** | 10/10 | 1.153–1.166 | 20.03 / 23.23 | 1.734 / 1.731 GB | ≥ 1.05; RSS ≤ +1% | **PASS** |
| T3 | Phi-3 mini 3,900 | **1.109** | 10/10 | 1.087–1.124 | 5.184 / 5.740 | 8.086 / **8.224** GB (**+1.7%**) | ≥ 1.02; RSS ≤ +1% | **FAIL (memory)** |
| R1 | 0.5B 128 | 1.017 | 8/10 | 0.992–1.025 | 83.87 / 84.84 | 0.539 / 0.539 GB | report (≥ 0.98) | no short-context cost |
| C1 | 0.5B 3,900, A/A | 0.9996 | 4/10 | 0.984–1.007 | 36.35 / 36.32 | 0.738 / 0.737 GB | 0.98–1.02 | in band: the session stands |

**Against the prediction.**
- T1 and T2 landed above the registered bands (1.06–1.14, 1.05–1.13) and under the amended upper ends (about 1.2), as the
  amendment said they could.
- T3 landed above its band (1.02–1.08).

**T3's memory.** Its median peak RSS is 138 MB higher tiled than in rows. T3 therefore does not pass the four-condition rule as
registered, and it is reported that way.
- The cause is not yet known. A regrow at the last tile does not fit: 3,933 positions never open a tile past the 3,940-row
  reservation.
- Next, with no decision needed: read T3's per-cell RSS to tell systematic from spread, then find the allocation. A fix gets a
  registered T3 re-run of its own; this reading does not change.

**What goes to Francis (registration, "Some pass").** The per-model reading as it stands:
- 0.5B and 1.5B pass both bars.
- Phi-3 is 1.109× faster, bit-identical, and fails memory by 0.7 points while that is diagnosed.
- Adoption across every K reader is his call.

## T3's memory: diagnosis, and T3b registered, 2026-12-01 12:23 PST, before any T3b cell

**Read from the box (no timing).** T3's extra RSS is systematic: every B cell sits above every A cell (B 8.14–8.39 GB, A 7.86–8.13
GB). The B cell read about 24,600 more minor faults than the A cell beside it, about 96 MB at 4 KiB.

**Diagnosis.** It is not more memory held.
1. **Same allocation (cache only).** A Phi-3-shaped cache (4 layers, the benchmark's 3,909-row reservation, 3,933 appends)
   allocates the same 1,253.6 MB in both layouts, with the same regrow count and capacities. That scratch test was not committed.
2. **Same live heap (full decode).** One A and one B cell of the real benchmark on a second amd64 box (an Intel i5-8257U, memory
   only, not timing) end with the same live heap, 6,027 MB after GC. Peak RSS there went the other way: A 8.36 GB, B 7.76 GB.
3. **The transient.** The benchmark reserves depth + b.N + 8 rows with b.N read before `b.Loop`, which is 3,909, and decodes to
   3,933, so every layer regrows once near the end. Peak RSS is then set by old and new arrays both resident until the forced
   release.
4. **The layout difference.** A tiled K opens whole 16-row tiles, so with an unrounded reservation it ran out at the tile opening at
   3,904, five positions before V. The two arms therefore regrew at different moments, which shifts that transient.

**The fix.** It is in `Cache.SetKeyTile`: K is reserved in whole tiles, at most 15 rows a layer, reserved and not touched.
`TestKVKeyTile_regrowsWithRows` holds the regrow positions equal in both layouts. It fails without the fix (16 tiled against 21 in
rows) and passes with it.

**T3b, registered now.** It is T3 again with `run_ab.py` unchanged, on the binary at this commit, into `<out>/T3b`:
- Phi-3 mini at 3,900, tiled ÷ rows, 10 pairs.
- **The same bars as T3:** ≥ 9/10 pairs faster, median ≥ 1.02, peak RSS median of B not above A's by more than 1%.
- **What it decides.** It decides T3's memory condition only. T3's speed reading above stands as read.
- **Outcomes.** If T3b passes, Phi-3 joins T1 and T2 as a pass. If it fails, Phi-3 is reported to Francis as failing memory,
  with this diagnosis.
- **Stopping rule:** fixed N.
- **Cost:** 20 cells, about 15 minutes with load settling.

## T3b, read 2026-12-01 15:30 PST: PASS (memory condition met)

**The run.** On nobara, 15:1x–15:28 PST, by the box's owner session, binary at `a6d940a81` with aikit `875ef8c`.
`TestKVKeyTile_` passed on Zen 3, including `regrowsWithRows`. 20 cells, none void.

| id | median B ÷ A | pairs faster | range | A / B tok/s | peak RSS median A / B | reading |
|---|---|---|---|---|---|---|
| T3b | 1.205 | 10/10 | 1.186–1.231 | 5.162 / 6.232 | 8.096 / **8.050** GB | **memory condition met: PASS** |

**Phi-3 now passes all of the four-condition rule:**
- memory, from T3b: B's median RSS is 46 MB under A's;
- speed and band, from T3's registered reading: 1.109, 10/10, above its ≥ 1.02 bar;
- bit-identical (the tests above).

**T3b's speed-up is 1.205, above T3's 1.109.** T3b was registered for memory only, so the decision rests on 1.109. The difference fits
the diagnosis: in T3 the tiled arm's early K regrow (copying about 1.5 GB of K) fell inside the timed tokens, and the fix moved it
to where the row arm's falls.

**All three decision cells pass.** By the registration, the reading goes to Francis for adoption: a full implementation over every K
reader, brought back before it is armed.

## Prefill check: registration, 2026-12-01 18:21 PST, before any prefill cell

**Why.** Francis approved the full implementation on 2026-12-01 (about 17:51 PST), unarmed until he sees it. In it, batched prefill
reads the tiles as well:
- the acc64 QK runs `MatmulQKAcc64Tiled` once per query row;
- the f32 fast path's K gathers read the tiles.

The decode A/B above did not time prefill. This check asks one question: does prefill regress with K tiled? It is not a ship
claim for prefill.

**Instrument.** `BenchmarkPrefillLong`, which runs the served prefill path (`prefillLogits`, the f32 fast attention by default);
`GOINFER_BENCH_KTILE=1` on arm B, `ktile` reported. Runner `run_prefill_ab.py` here (the decode runner with the benchmark,
`GOINFER_PREFILL_LEN` and a cell's prefill count swapped in, void rule unchanged), under the exclusive lock. One binary: goinfer
branch `ks-attn-ktile` at this commit with aikit `875ef8c`.

| id | comparison (tiled ÷ rows) | prompt | prefills a cell |
|---|---|---|---|
| P1 | 1.5B | 3,900 | 2 |
| P2 | 1.5B | 512 | 8 |
| P3 | Phi-3 mini | 3,900 | 1 |

**Bar (no regression):** each cell's median tiled ÷ rows **≥ 0.98** over 10 pairs.
- **Pass:** the full implementation goes to Francis with the decode reading.
- **A cell under 0.98:** that prefill path is fixed, or the change is proposed for decode only, before anything goes to him.

**Prediction:** 1.00 ± 0.02. Prefill attention is a small share at these lengths, and the gathers copy the same bytes.

**Cost:** 60 cells, about 30–45 minutes.

## Re-run on the current main: registered 2026-12-02 10:49 PST, before any of its cells

**Why.** T1 to T3 ran on the main of 2026-12-01 morning, with at most 6 decode attention workers and the scalar softmax exp. Main has
since gained one attention worker per head on x86 and the vector exp (aikit v1.83.0). Both change QK's share of the token, so the
numbers above no longer say what making the tiles the default would do. Main is merged into this branch, and aikit's main into its branch.

**What runs.** `run-ab.sh` as it is, on the merged head's binary, into a new output directory: the same five comparisons (the 0.5B, 1.5B
and Phi-3 at 3,900, the 0.5B at 128, the A/A control), 10 pairs each. The tests named `TestKVKeyTile_` pass on the machine first.

**Bars: T1 to T3's, unchanged.** Each decision cell faster on at least 9 of 10 pairs; median at least 1.06 (0.5B), 1.05 (1.5B) and 1.02
(Phi-3); peak RSS median not above the row arm's by more than 1%. The control within 0.98 to 1.02, or the session is void.

**Prediction:** 1.08 to 1.16 (0.5B), 1.08 to 1.18 (1.5B), 1.05 to 1.20 (Phi-3). The faster softmax raises QK's share; the wider fan-out
lowers attention's share of the token and may move QK from arithmetic to the memory's read rate.

**What it decides.** This reading, not T1 to T3's, goes with the question of making the tiles the x86 default. A model that misses its
bar is reported as missing it. **Stopping rule:** fixed N. **Cost:** 100 cells, about 40 to 60 minutes.

## Prefill check: result, read 2026-12-02 12:17 PST: speed PASS on P1 to P3; Phi-3's peak memory is 23% higher tiled

Ryzen 9 5900XT, exclusive lock, binary at `b6eddda79`, 60 cells, none void. P1 stopped at its 21:25 cut-off on 2026-12-01 and was resumed
from its saved cells on 2026-12-02.

| id | median tiled ÷ rows | pairs faster | range | peak RSS median, rows / tiled |
|---|---|---|---|---|
| P1 1.5B, 3,900 | 1.023 | 6/10 | 0.902–1.077 | 1.995 / 2.015 GB |
| P2 1.5B, 512 | 1.021 | 9/10 | 0.988–1.059 | 1.407 / 1.412 GB |
| P3 Phi-3, 3,900 | 0.992 | 5/10 | 0.936–1.041 | 5.835 / **7.188 GB** |

All three meet the registered bar (0.98). The check registered no memory bar; the four-condition rule has one, and P3 is 1.35 GB over it:
all ten tiled cells (6.76 to 7.23 GB) sit above all ten row cells (5.831 to 5.839 GB). The tiled arm takes three times the minor faults.

**What is known.** Since the T3b fix, `SetKeyTile` reserved K again after the row pad had, so a tiled cache allocated one K more
(`TestKVKeyTile_reservesKOnce` read exactly that; K here is 1.54 GB). It is fixed: the rows are rounded up before anything is reserved.
**What is not known:** whether that is the 1.35 GB. On a second amd64 box (i5-8257U, transparent huge pages "madvise"; the Ryzen box is
"always") a 1,600-token Phi-3 prefill peaks at 4.045 GB in rows, 4.046 tiled before the fix and 4.045 after it.

## P3 memory: the cause, found 2026-12-02 13:47 PST on a second box; the registered three-arm run was not needed

A three-arm run on the Ryzen box was registered at 12:39 PST and withdrawn before any cell, when the second amd64 box (i5-8257U)
reproduced the gap at 3,900 tokens. Peak RSS of one Phi-3 prefill there:

| version | 1,600 tokens (two runs each) | 3,900 tokens |
|---|---|---|
| rows | 4.045 / 4.045 GB | 5.957 (one run), then 5.957 / 5.957 |
| tiled, as P3 measured it | 4.046 / 4.046 | **6.904** |
| tiled, K no longer reserved twice | 4.045 / 4.045 | **6.833** |
| tiled, `ReserveRows` exact as well | not run | **5.958 / 5.958** |

- **The double reservation was not the cause.** It was a flaw and is fixed (`TestKVKeyTile_reservesKOnce`), but alone it left the gap.
- **The cause was `Cache.ReserveRows`.** A prefill past one pass (2,048 rows) reserves the rest of the prompt after its first pass. For a
  tiled K it asked for 16 rows more than needed, which the reservation did not have, so every layer's K was reallocated, copied and
  left as garbage. A 1,600-token prompt is one pass, which is why it showed nothing.
- **Fixed:** K grows by the rows its store does not hold yet. `TestKVKeyTile_prefillKeepsItsReservation` drives a prefill in several
  passes and holds K and V to the arrays they were given; it fails on the old arithmetic.

## P3b: registered 2026-12-02 13:47 PST, before any of its cells

**What.** P3's comparison again on the fixed code, for memory: Phi-3 mini, 3,900 tokens, tiled ÷ rows, `run_prefill_ab.py` with
`--models P3M --depths 3900 --tokens 1 --blocks 1 --ktile-b`, one A B B A block (4 cells) on the Ryzen box.
**Bar:** the tiled arm's median peak RSS not above the row arm's by more than 1%. P3's speed reading stands; one block reads no speed.
**Why one block:** P3's ten row cells lay within 8 MB of each other and the gap was 1.35 GB.
**A miss:** the tiled K does not go forward until the rest is found.
**Cost:** about 20 minutes.

**The decode re-run** registered above runs on this head or later instead of the one it was registered at; nothing else in it changes.

## P3b, read 2026-12-02 16:18 PST: PASS, and the decode re-run is held

**The run.** Ryzen 9 5900XT, exclusive lock, binary at `c0654e4b9` with aikit `a2d1992`, 4 cells, none void. The seven `TestKVKeyTile_`
tests pass on the machine first.

| arm | peak RSS of its two cells | median |
|---|---|---|
| rows | 5.832 / 5.837 GB | 5.835 GB |
| tiled | 5.833 / 5.834 GB | 5.834 GB |

**Tiled ÷ rows 0.9998** (bar: at most 1.01; P3 read 1.23). The tiled K holds no extra memory in a prefill. One block reads no speed.

**The decode re-run has not started.** The machine's CPU clock was found to fall to about 0.77 GHz on all cores in some runs with 24 or
32 busy threads, for a cause not yet known. The re-run waits for a steady clock. Its registration stands.

**The timings above were taken on the same machine without the clock recorded.** The arms were interleaved and the A/A control of the
decode session read 0.9996, so a large effect on the decode medians is unlikely, but nothing read here rules out a partial one. The
prefill cells use more threads and spread more (P1 0.902 to 1.077). Memory readings and bit-identity do not depend on the clock.
