# PT14-r3: the 2,048-token append at 24,576 keys on Qwen3.6-35B-A3B, measured directly (an RTX 2070 SUPER, 8 GB)

**Status: read 2026-12-14. `r3`: attention is the largest part of the append's wall time, so `PT14`'s condition is
met.** Attention takes 4.428 s and the MoE FFN 3.314 s of a 9.280 s wall. The gap is 1.114 s, against a spread of 0.009 s
over six rounds. `r2` (`8,192@16,384`), read by the same rule, is **not met**: the MoE FFN is ahead of attention by
0.157 s (13.229 s against 13.073 s of a 32.451 s wall), against a spread of 0.005 s. The registered rule decides `PT14` on
`r3`.

## Registration (committed 2026-12-14 11:15 PST, before the first timed cell)

**Question.** Is attention the largest part of the `r3` append's *wall* time (2,048 tokens appended onto 24,576 held keys,
written `2,048@24,576`)? `PT14`'s rule builds an `hd = 256` fused attention kernel only if it is. The earlier record
(`docs/measurements/pt14-35b-append-price-2026-12-14/README.md`) never measured `r3` (it subtracted two single-run cold
cells) and compared parts against a category sum that counts the MoE expert DMA twice.

**Why the old sum double-counts, and the instrument that does not.** The fully lapped profile (`F`, the existing
`prefillProf` with its MoE sub-part laps) syncs the stream before and after every expert miss, so each expert copy runs
alone and is charged in full, although an unprofiled pass runs it under the expert launches. The expert DMA stream is
started and drained inside the expert-major MoE FFN, so nothing else overlaps it. This record adds a category-only profile
(`C`, `prefillProf.noParts`): stream syncs at the category boundaries only (gemv, attn, rec, glue, moeFFN), none inside the
MoE FFN, so the copies overlap the launches as unprofiled and `moeFFN` charges them once. A smoke cell before registration
(`2,048@2,048`, one round) read `C`'s category sum at 5.201 s against the unprofiled wall's 5.213 s, while `F` read 6.226 s.

**Metric.** Each category's time on the critical path = its `C` time, per round. The decision quantity is
`D = attn_C - moeFFN_C` per round. `F`'s sub-parts and `catSum` shares are reported, and do not decide.

**Instrument validity check.** The median `C` category sum must be within 3% of the median unprofiled wall. If it is not,
the `C` parts still carry sync overhead of a size that could decide, and the verdict is *ambiguous (instrument)*.

**Cells and runs.** One process per cell, one session, the exclusive timing lock held for the whole run:
`backend/cuda/prefill_decomp_test.go:TestPrefillDecomp` with `-decomp.nocold -decomp.rounds 6`
(`runDecompRounds`). After one untimed pass and one traced pass, six rounds, each `U` (unprofiled) then `C`, with `F` after
`C` in rounds 1, 3 and 5: 6 unprofiled, 6 category-only and 3 lapped passes, interleaved. Every pass re-prefills the
24,576-key prefix from `Reset` (untimed) and then times the 2,048-row append, so every pass enters the append with the same
KV, recurrent state and expert-cache contents. Every pass's last-row logits hash must equal the untimed pass's.
- `r3` (primary): `GOINFER_DECOMP_K=26624 -decomp.ctx 32768 -decomp.append 2048`.
- `r2` (secondary, same rule, so both rows use the overlap-aware metric): `GOINFER_DECOMP_K=24576 -decomp.ctx 32768
  -decomp.append 8192`. Run after `r3` in the same session.
- Checkpoint `/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` (local NVMe), `GOINFER_DECOMP_MOECACHE=1`
  (expert cache on; the smoke cell's plan: 1,024-row passes, 48 expert slots a layer, KV8a recurrent checkpoint 62.8 MiB,
  compositor holding 157 MiB VRAM).

**Decision rule (per cell).** Over the six rounds: spread `S = max(D) - min(D)`.
- `median(D) > S` and `min(D) > 0`: attention is the largest part → `PT14`'s condition **met**.
- `median(D) < -S` and `max(D) < 0`: the MoE FFN is the largest part → **not met**.
- Otherwise: **ambiguous**, parked.
Attention must also exceed `gemv_C`, `rec_C` and `glue_C` in every round for *met*; the MoE FFN must exceed them for *not
met*. `r3` decides `PT14`; `r2` is read by the same rule and reported beside it.

**Void and stopping rule.** A pass started with the 1-minute load average above 8.0 (16 cores) or under 2 GiB
`MemAvailable` is void: printed `VOID`, re-run in place up to three times, listed here, never averaged. A logits mismatch
fails the run. Fixed N, no early stop. Expected wall: `r3` about 27 min (17 passes of about 90 s: a 79 s prefix plus a 9-10 s
append, plus the load), `r2` about 25 min; start about 11:20 PST, finish about 12:15 PST.

## Result

Medians over six rounds, in seconds. `U` is the unprofiled wall. `C` is the category-only profile (the metric): each part's
time on the critical path, with the expert DMA counted once. `F` is the fully lapped profile, reported only. No pass was
void. Every pass of a cell produced the same last-row logits hash (`r3` `e3433bfb39dd9c27`, `r2` `296f67318de2490b`).

| cell | `U` wall (range) | gemv | attn | rec | glue | moeFFN | `C` sum / `U` wall | `D` = attn - moeFFN, median (spread `S`) | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r3` `2,048@24,576` | 9.280 (9.237-9.282) | 1.365 (14.7%) | **4.428 (47.7%)** | 0.143 (1.5%) | 0.019 (0.2%) | 3.314 (35.7%) | 0.9988 | **+1.114** (0.009) | **met** |
| `r2` `8,192@16,384` | 32.451 (32.440-32.456) | 5.461 (16.8%) | 13.073 (40.3%) | 0.573 (1.8%) | 0.077 (0.2%) | **13.229 (40.8%)** | 0.9988 | **-0.157** (0.005) | **not met** |

Percentages are of the median `U` wall. Each category's range over the six `C` passes is within 0.024 s (`analysis.txt`).
The `C` sum lands 0.12% under the `U` wall on both cells, well inside the registered 3%, so the instrument is valid.
Attention also exceeds gemv, rec and glue in every round of both cells.

**What the double count was.** `F`'s MoE FFN reads 4.321 s on `r3` and 17.351 s on `r2`: 1.007 s and 4.122 s more than
`C`. That is the expert DMA the unprofiled pass runs under the expert launches, about 59% of `F`'s `admit` part
(1.709 s and 6.913 s) on both cells. Everything outside the MoE FFN reads the same under `C` and `F` (attention 4.428
against 4.430, and 13.073 on both).

| cell | `F` route | admit | expert | fold | shared | moeFFN | `F` sum | `F` wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r3` | 0.355 | 1.709 | 1.447 | 0.043 | 0.729 | 4.321 | 10.278 | 10.305 |
| `r2` | 1.416 | 6.913 | 5.786 | 0.174 | 2.919 | 17.351 | 36.536 | 36.642 |

**Against the earlier record.** Its derived `r3` attention (4.42 s) holds: measured, 4.43 s. Its derived `r3` MoE FFN
(4.46 s) was the double-counted figure; the lapped instrument measured directly reads 4.32 s, and the critical-path figure
is 3.31 s. The review's estimates held: `r3` MoE 3.3-3.7 s (measured 3.31 s), and `r2` a near tie (measured 13.23 s MoE
against 13.07 s attention). The `r2` trace counts match the earlier record exactly (517,738 launches; 15,298 hits and
43,507 misses at 48 slots). On `r3` the trace reads 129,880 launches, 530 folded split-KV groups, 18,434 MiB over 43,696
async uploads, and 3,825 hits against 10,924 misses (25.9%).

**What it says about `PT14`.** On `r3`, the append the rule names, attention is the largest part, at 47.7% of wall: the
condition is met. On `r2` the MoE FFN leads by 0.5% of wall, a real gap by the rule but a small one. Any faster
`hd = 256` attention would have to give up bit-identity (the earlier record's section on `PT14`), so building it still
needs its own registered fidelity gate and the maintainer's decision. This record settles only which part is largest.

## Provenance

- **Machine:** an RTX 2070 SUPER, 8 GB (driver `620.70.06`), an AMD Ryzen 9 5900XT (16 cores), 64 GB DDR4 at 2,133 MT/s,
  Linux `7.3.4`. The desktop compositor held a 157 MiB CUDA context (844 MiB in use on the card before the load). GPU
  temperature was 49 °C at the start and 63-64 °C at the end of each cell.
- **Tree:** `4f9eeaaad` (`main` `b000b5d58` plus this record's profile seam and rounds driver), Go 1.27.2, `aikit v2.2.1`.
  The test binary was built once from that commit, and both cells ran it: `run.sh`, beside this file.
- **Checkpoint:** `/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` on local NVMe, sha256 `0038995107f7…`.
  Plan: 1,024-row passes, 48 expert-cache slots a layer (3.20 GiB), KV8a recurrent checkpoint 62.8 MiB, `-ctx 32768`.
  Peak `VmHWM` was 37.2 GB with `VmSwap` 0.
- **Lock and load:** the exclusive timing lock (label `pt14-r3`) was held for both cells, from 11:13:27 to 12:02:10 PST
  (`r3` 11:13-11:39, `r2` 11:39-12:02). At each pass's start, the 1-minute load average was 1.05-2.64 and `MemAvailable`
  was 39.8-40.0 GiB, so no pass was void.
- **Disclosures:**
  - Another session ran CPU-only compiles (`go vet`, staticcheck and a `go test -c`) without the lock from 11:13:30 to
    11:15:05 PST. That window covered this run's model load and untimed warm pass, and no timed pass started in it; the
    traced pass began at about 11:15:40.
  - The photo server on this box (about 0.4 of a core, no GPU context) ran through `r3`'s rounds 1-5. It was paused from
    11:36:11 to 12:02:19 PST, covering `r3`'s round 6 and all of `r2`. `r3`'s round-6 `C` pass agrees with rounds 2-5 to
    within 0.005 s in every category.
  - The registration's header says 11:15 PST. Its commit, `4f9eeaaad`, is stamped 11:13:17 PST, and the first timed pass
    came after the warm and traced passes, at about 11:17 PST.
- **Raw:** `r3.log`, `r2.log` (every pass's `[round]` line), `smoke.log` (the pre-registration smoke cell), `analyze.py`
  and its output `analysis.txt`.
