# PT14-r3: the 2,048-token append at 24,576 keys on Qwen3.6-35B-A3B, measured directly (an RTX 2070 SUPER, 8 GB)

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

Pending.
