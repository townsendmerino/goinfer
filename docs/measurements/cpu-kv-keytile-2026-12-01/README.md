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
