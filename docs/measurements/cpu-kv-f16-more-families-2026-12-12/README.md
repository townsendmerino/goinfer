# PT3: the CPU f16 KV cache's fidelity on more families (registered 2026-12-12, before any run)

**Status: Gemma 2 2B PASSES; Gemma 3 4B DOES NOT PASS (criterion (c)); Command R7B AMBIGUOUS → PARKED (criterion (c) at 1.087×, inside the 1.05 to 1.10 band; run 2026-12-15 on the machine that built the references).**
Command R7B keeps `auto` = f16, decided 2026-12-15 (dated section).
The Gemma 3 4B miss is one ill-conditioned row that f32-size noise also flips; `auto` stays f16 for it, decided 2026-12-13 (dated section). The registration is unchanged from the commit
that added it, before any run.

**Question.** Since goinfer #1610 the CPU's `--kv auto` is f16 for every family whose attention reads f16 rows. The
fidelity gate behind that has run on Phi-3 mini and Qwen2.5-Coder-0.5B only
(`docs/measurements/cpu-kv-f16-2026-11-23/README.md`). Does f16 hold the same criteria on Gemma 2 2B, Gemma 3 4B and
Command R7B?

**Instrument.** `TestCPUKVF16GateVsReference` (`decoder/`), unchanged but for three rows in its model table: `G22B`
(Gemma 2 2B, the Q8_0 GGUF), `G34B` (Gemma 3 4B) and `CR7B` (Command R7B), each at int4, the default quant, on the same
checkpoint its `TestPrefillGateReference` row reads. Both arms (f32 cache, f16 cache) are teacher-forced on the
reference tokens of held-out set B at K = 3,900, 64 positions × 10 prompts, and scored against the CPU f32 reference.
Tier 1 by cost, registered because the result decides a default.

**Criteria, unchanged** (f16 against f32): (a) hard flips ≤ f32 + 2√f32; (b) mean agreement ≥ f32 − 1.0 pt and f16 ≥ f32
on at least half the prompts; (c) mean KL ≤ 1.10 × f32's. AMBIGUOUS → PARKED: (b) within its last 0.2 pt, or (c) in
1.05 to 1.10×. Preconditions (a failed one voids the cell): the f16 arm's cache holds f16 rows; its decode rows differ
from f32's on every prompt; A/A is bit-identical on the first prompt.

**References.** The set-B references at K = 3,900 are copied from the machine that built them, not rebuilt; each file's
date, size and sha256 is recorded. That machine is under suspicion for an unrelated wrong result, so one more
precondition is read before a cell is scored: the f32 arm's own agreement with the reference must be at the level the
two families already gated show (86.72% mean agreement, KL 0.16, on the 0.5B). An f32 arm that disagrees with its
reference marks a suspect reference: reported, not scored.

**Machine.** An Intel i5-8257U laptop (4 cores, 8 threads), 16 GB, CPU only. Every load is fit-checked by the tool's
plan at K = 3,900 for two loaded models before it runs; a family whose two loads do not fit is not run here, and the
record says what the plan said. One family per process, the smaller first, under the exclusive timing lock; the
process's `VmSwap` is watched and a run that swaps is stopped.

**Stopping rule.** Fixed: all 10 prompts of a cell. No early stop, no re-run without a named mechanism. No cell is void
for load: nothing is timed and no speed is quoted.

**What each outcome means.**
- PASSES: evidence that `auto` = f16 is safe for the family. Nothing changes.
- DOES NOT PASS or PARKED: the maintainer's call (keep `auto` at f16 for the family and disclose, or take it out of the
  default). No default moves in this work; the record names the criterion and the numbers.
- Did not fit, or a suspect reference: no verdict; the record says what is missing.

## Inputs, copied 2026-12-12 16:24 to 16:28 PST

Copied from the machine that built the references, while its timing lock was free and held shared for the copy; sha256
compared on both sides for all 75 files, equal (`*-inputs.sha256-prefix.txt` lists each family's). Reference files as
found there: `G22B-K3900-p0..9.bin`, 66,560,264 bytes each, dated 2026-11-09; `G34B-K3900-p0..9.bin`, 68,174,344 bytes
each, dated 2026-10-22; `CR7B-K3900-p0..9.bin`, 66,560,264 bytes each, dated 2026-10-25. The G22B reference key's
checkpoint sha256 equals the copied GGUF's (`2d448a9a…debe`).

## Gemma 2 2B (`G22B:3900`), read 2026-12-12 17:45 PST: PASSES

`gemma-2-2b-it-Q8_0.gguf` at int4, set B (10 prompts × 64 positions), binary at `5f4a73aac`, 16:29 to 17:42 PST under
the exclusive lock, one process. Fit plan before the run (`goinfer-chat fit -quant int4 -ctx 3964 -backend cpu`):
1.85 GiB weights + 1.05 GiB KV and scratch a load, two loads against 9.48 GiB. Log: `g22b-fidelity.log`.

Preconditions held: the caches are f16 and f32; f16's rows differ from f32's on 10 of 10 prompts; A/A bit-identical
over 64 rows. The f32 arm against the copied reference reads 87.97% mean agreement and KL 0.0989, at the level of the
families already gated (86.72% and 0.16 on the 0.5B), so the reference is not suspect.

| | f32 | f16 | bar | |
|---|---|---|---|---|
| (a) hard flips | 13 | 14 | ≤ 13 + 2√13 = 20.2 | pass (not strict) |
| (b) mean agreement | 87.97% | 88.12% (+0.16 pt) | ≥ f32 − 1.0 pt, f16 ≥ f32 on ≥ half | pass, 5 of 10 prompts: exactly the bar |
| (c) mean KL | 0.098875 | 0.101019 | ≤ 1.10× | pass, 1.022× (not in the 1.05 to 1.10 parked band) |

The paired count sits on its bar: f16 is below f32 on the first five prompts (−1.56 pt on four, −6.25 pt on one) and
above it on the last five (+1.56 to +4.69 pt). Each prompt is 64 positions, so 1.56 pt is one token.

**Host bytes**, from the caches at depth 3,963: f32 422,043,648 B of K/V, f16 211,021,824 B (exactly half). The
process's peak resident memory was 5.85 GB with both models loaded; it used no swap.

## Gemma 3 4B (`G34B:3900`), read 2026-12-12 19:35 PST: DOES NOT PASS, on criterion (c)

`gemma-3-4b-it` (safetensors) at int4, set B (10 prompts × 64 positions), binary at `5f4a73aac`, 17:42 to 19:28 PST
under the exclusive lock, one process. Fit plan before the run: 2.31 GiB weights + 0.60 GiB KV a load, two loads
against 10.53 GiB. Log: `g34b-fidelity.log`.

Preconditions held: the caches are f16 and f32; f16's rows differ from f32's on 10 of 10 prompts; A/A bit-identical
over 64 rows. The f32 arm against the copied reference reads 81.88% mean agreement and KL 0.1986: lower agreement than
the three families gated so far (86.72%, 87.97%), not a disagreement, and both arms are scored against the same
reference. The cell is scored.

| | f32 | f16 | bar | |
|---|---|---|---|---|
| (a) hard flips | 38 | 40 | ≤ 38 + 2√38 = 50.3 | pass (not strict) |
| (b) mean agreement | 81.88% | 81.41% (−0.47 pt) | ≥ f32 − 1.0 pt, f16 ≥ f32 on ≥ half | pass, 6 of 10 prompts |
| (c) mean KL | 0.198587 | 0.223375 | ≤ 1.10× | **miss, 1.125×** |

**Where the miss sits.** One prompt carries it. On prompt 1 the f16 arm's KL is 0.31638 against f32's 0.05487
(+0.26151), with 4 hard flips against 1 and agreement 89.1% against 93.8%. Over the other nine prompts f16's summed KL
is 0.993× f32's, and f16's KL is the higher on 5 of the 10. This is a description of the registered run, not a second
reading of it: the registered criterion is the ten-prompt mean, and it misses. No re-run was made; none is proposed
without a mechanism, and none is known. What a mechanism search could start from: Gemma 3 is the only family gated so
far with sliding-window layers (its cache at depth 3,963 is 162 MB at f32 against Gemma 2 2B's 422 MB), and prompt 1's
A/A check is bit-identical, so the difference on that prompt is deterministic, not noise between runs.

**What this means, per the registration.** The maintainer's call: keep `auto` at f16 for this family and disclose, or
take it out of the default. No default was changed here. The gate's own failure text ("auto stays f32 for this family")
predates goinfer #1610; `auto` is f16 for this family today.

**Host bytes**, from the caches at depth 3,963: f32 162,324,480 B of K/V, f16 81,162,240 B (exactly half). The
process's peak resident memory was 10.70 GB with both models loaded (lowest `MemAvailable` 2.76 GB); it used no swap.
The fit plan above does not price the 8.6 GB checkpoint being mapped while the weights are quantized.

## Command R7B (`CR7B:3900`) on the laptop, 2026-12-12: not run, the gate's two loads do not fit

`goinfer-chat fit -quant int4 -ctx 3964 -backend cpu` on the copied checkpoint (2026-12-12 19:35 PST, 10.66 GiB
available): one load is 4.65 GiB resident + 0.99 GiB KV = 5.64 GiB, "fit is tight", 76% of the 7.46 GiB budget. The gate
holds an f32-cache model and an f16-cache model in one process, so it needs 11.28 GiB, over both the budget and the
memory available; the second load would be refused. Gemma 3 4B, planned at 2.91 GiB a load, peaked at 10.70 GB
resident, which says the same from the other side. Not run, not shrunk.

What it needs: a machine with about 16 GiB available for one process, or a gate that scores the two arms one after the
other instead of holding both (the arms are deterministic, so the scores would be the same; that is a change to the
instrument and is not made here). Its ten references are on this machine's disk, sha256 equal to the source's.

The checkpoint copy itself (16 GB, 19:30 to 19:34 PST) could not be checksum-compared: the source machine closed the
connection as the comparison started and stopped answering. The copy was used only for the fit plan above and has been
deleted.

## Command R7B (`CR7B:3900`), read 2026-12-15 10:20 PST: AMBIGUOUS → PARKED, on criterion (c)

**Machine, changed from the registration by the maintainer's choice of 2026-12-14:** the desktop that built the set-B
references, an AMD Ryzen 9 5900XT (16 cores, 32 threads), 62 GB, RTX 2070 SUPER (not used: CPU only). The instrument,
criteria, cell and stopping rule are the registered ones; only the machine differs, because the laptop could not hold
the two loads.

`command-r7b` (safetensors, read from local NVMe) at int4, set B (10 prompts × 64 positions), binary at `abdc5eebe`
(`TestCPUKVF16GateVsReference` is unchanged since `5f4a73aac`, which ran the other two cells), 07:43 to 10:20 PST under
the exclusive timing lock, one process. Fit plan before the run (`goinfer-chat fit -quant int4 -ctx 3964 -backend cpu`,
build `50e68f1d8`): 4.63 GiB dense + 0.99 GiB KV a load, two loads against 55.33 GiB free. Log: `cr7b-fidelity.log`.

**References.** Read in place, not copied: the ten files the 2026-12-12 copy was taken from, unchanged (66,560,264 bytes
each, dated 2026-10-25; `cr7b-inputs.sha256-prefix.txt`). Their key's checkpoint hash (`dir:914cc2bf…c968b`) was
recomputed from the checkpoint directory before the run and is equal, so the references are for this checkpoint.

Preconditions held: the caches are f16 and f32; f16's rows differ from f32's on 10 of 10 prompts; A/A bit-identical over
64 rows. The f32 arm against the reference reads 91.56% mean agreement and KL 0.0317, above the level of the families
already gated (86.72% and 0.16 on the 0.5B, 87.97% and 0.099 on Gemma 2 2B), so the reference is not suspect. The cell is
scored.

| | f32 | f16 | bar | |
|---|---|---|---|---|
| (a) hard flips | 7 | 11 | ≤ 7 + 2√7 = 12.3 | pass (not strict) |
| (b) mean agreement | 91.56% | 91.56% (+0.00 pt) | ≥ f32 − 1.0 pt, f16 ≥ f32 on ≥ half | pass, 7 of 10 prompts (3 above, 4 equal) |
| (c) mean KL | 0.031726 | 0.034498 | ≤ 1.10×; 1.05 to 1.10× parks | **in the parked band, 1.087×** |

**Where the KL gap sits.** It is spread, not one prompt: f16's KL is the higher on 6 of the 10 prompts (prompts 2, 3, 5,
6, 7 and 10), and the largest, prompt 2 (0.0564 against 0.0451), is 41% of the summed gap. Without prompt 2 the ratio
over the other nine is 1.060, still in the band. This is a description of the registered run, not a second reading: the
registered criterion is the ten-prompt mean. No per-row breakdown was taken and no re-run was made; none is proposed
without a mechanism. Hard flips: f16 has one more than f32 on prompts 4, 6, 7 and 9, and the same on the other six.

**What this means, per the registration.** AMBIGUOUS → PARKED is the maintainer's call, as DOES NOT PASS is: keep `auto`
at f16 for this family and disclose, or take it out of the default. No default was changed here. The gate's own failure
text ("auto stays f32 for this family") predates goinfer #1610; `auto` is f16 for this family today.

**Decision, 2026-12-15 (the maintainer): keep the f16 default for Command R7B and disclose the parked reading.** The reason:
its KL ratio, 1.087×, is inside the parked band rather than over the 1.10 fail line, and hard flips and agreement both pass.
The registered verdict stays AMBIGUOUS → PARKED. The disclosure is in `docs/kv-precision-matrix.md` § "Measured cost of
the lossy cells" and the changelog.

**Host bytes**, from the caches at depth 3,963: f32 259,719,168 B of K/V, f16 129,859,584 B (exactly half). The
process's peak resident memory (`VmHWM`) was 30.8 GB, reached while the bf16 safetensors were quantized at load (11.8 GB
resident while scoring); it used no swap. Nothing was timed; the run took 2 h 36 min, about 14 to 20 minutes a prompt.

## Summary

| family | cell | (a) hard flips, f16 / f32 | (b) mean agreement, f16 / f32, prompts | (c) KL ratio | verdict |
|---|---|---|---|---|---|
| Gemma 2 2B | `G22B:3900` | 14 / 13 | 88.12% / 87.97%, 5 of 10 | 1.022 | PASSES |
| Gemma 3 4B | `G34B:3900` | 40 / 38 | 81.41% / 81.88%, 6 of 10 | 1.125 | DOES NOT PASS (c) |
| Command R7B | `CR7B:3900` | 11 / 7 | 91.56% / 91.56%, 7 of 10 | 1.087 | AMBIGUOUS → PARKED (c) |

Two things these runs do not show: any speed (nothing was timed), and any family at another depth or prompt set.

## Gemma 3 4B: where the KL miss comes from (2026-12-13)

**Finding: the whole miss is one scored row, and f32-rounding-size noise moves that row as far as the f16 cache does.** It
is not a defect of the f16 cache, a layer type or an overflow. No default changed.

**Instrument.** Two test-only diagnostics in `decoder/cpu_kv_f16_gemma3_diag_test.go`, binary at `50e68f1d8` plus that
file, on an Intel i5-8257U laptop, 16 GB, CPU only, 2026-12-13 10:59 to 11:59 PST, under the shared timing lock (nothing
timed). Both read prompt 1 of set B at K = 3,900 and the copied `G34B-K3900-p0.bin` reference. Both run one int4 load, with
the f32-cache and f16-cache arms as shallow copies of it, as gate F1's `f1Arms` does.
`TestCPUKVF16Gemma3Diag` captures the residual after every layer at the 3,900 prompt positions, the residual and attention
context at the 64 scored positions, and the f32 cache's K/V statistics. It also decodes the f32 arm from a copy of its
post-prefill cache with chosen subsets of the stored rows rounded to f16. `TestCPUKVF16Gemma3NoiseControl` runs both arms
on loads without and with `GOINFER_NORM_ULP_NOISE` = 1 to 4, which nudges every norm vector by ±1 f32 ULP: a perturbation
about 2,000 times smaller than f16's rounding. The arms reproduce the registered prompt-1 KLs exactly (0.05487 and 0.31638).
Logs: `g34b-pt3b-diag-p1.log`, `g34b-pt3b-noise-p1.log`. Peak resident memory 7.9 GB and 10.9 GB, no swap.

**One row.** Prompt 1's f16-minus-f32 KL sums to +16.74 over its 64 rows, and row 35 carries +15.75 of it (f16 16.073, f32
0.319). Over 640 rows that one row is 0.0246 of the 0.0248 gap in mean KL. With it removed, the ten-prompt ratio is 1.0009;
with rows 35 and 36 removed it is 0.9986. Row 35 is the first row after the reference's own greedy continuation emits
`<end_of_turn>` (row 34) and is fed it. The reference gives `<end_of_turn>` again p = 0.9991. The f32 arm gives it 0.72.
The f16 arm gives it 1.0e-7 and puts 0.94 on `"\n\n"`. From row 36 on, all three repeat `<end_of_turn>`. Of the 20 Gemma set-B
references (Gemma 2 2B and Gemma 3 4B), only Gemma 3 4B's prompts 1 and 9 run past `<end_of_turn>`. Prompt 9 carries no
such gap: its f16 mean KL is below f32's (0.0946 against 0.1000).

**The row is ill-conditioned, whichever arm.** With f32-ULP noise on the norms, row 35 leaves the reference on every seed:

| norm noise | f32 arm: prompt-1 mean KL, row 35 KL | f16 arm: prompt-1 mean KL, row 35 KL |
|---|---|---|
| none (the registered draw) | 0.0549, 0.32 | 0.3164, 16.07 |
| seed 1 | 0.2269, 11.17 | 0.2159, 8.55 |
| seed 2 | 0.1691, 4.82 | 0.1319, 1.26 |
| seed 3 | 0.0701, 1.50 | 0.0976, 1.99 |
| seed 4 | 0.2130, 10.22 | 0.3186, 7.21 |

The f16 arm is the worse one on 3 of the 5 draws and the better one on 2. The registered f32 arm's 0.055 is the low end of
its own spread (0.055 to 0.227). The rest of prompt 1 is noise as well: without rows 35 and 36, f16's mean KL over f32's is
1.22, 1.15, 0.79, 1.24 and 1.07 on the five draws.

**The amplifier.** The int4 forward re-rounds activations to int8 at every projection (W4A8). A perturbation far below one
int8 step still flips rounding decisions, and those compound per layer (`applyNormULPNoiseDiag`'s contract,
`docs/code-notes/decoder.md` § "applyNormULPNoiseDiag"). Here: layer 0's stored K and V differ between the arms only by f16
rounding (relative 2.1e-4). By layer 1 they differ by 2.9e-2 (K) and 5.2e-2 (V), and the residual stream already differs by
0.7%. At the prompt positions the residual difference grows to 5.5–7% by layer 33, evenly over position bins
(0–512, …, 3,072–3,900), with no step at the sliding window's edge (1,024) or at a global layer. At row 35 it stays near the
prompt rows' level up to layer 23, then grows from 7% at layer 24 to 34% at layer 32 and 81% at layer 33.

**Ruled out.**
- *Overflow or underflow.* The f32 cache's largest |K| is 118 and largest |V| 444, against f16's 65,504. The rounding error
  is 1.9–2.25e-4 relative on every layer and head. At most 243 elements per head are subnormal in f16.
- *A layer type, K or V, or a position range.* Rounding subsets of the f32 arm's stored rows also moves rows 35 and 36, but
  by an amount that does not track how much was rounded. At row 35, rounding all rows gives KL 0.37, global layers only 7.47,
  sliding only 2.38, K only 1.06, V only 1.89, a single global layer 0.15 to 2.76. At row 36, rounding only layer 5 gives
  5.30 and K only 6.54. Rounding the global rows older than the window, or only the newest 1,024, both move row 35 (4.24,
  6.08).
- *The f16 read path.* The flip comes from f16-rounded rows decoded by the f32 path, and from no f16 at all (the noise
  arms), so it does not need the f16 kernels.

**What it means.** Criterion (c) is a mean of a per-row quantity with no upper bound. Here a single row that the arm's own
noise decides carries the whole verdict: 16 nats on one row of 640 is 0.025 of the mean. Gemma 3 4B's miss says nothing about
the f16 cache that the f32 arm under norm noise does not also show. No fix to the cache is evident: no layer type or value
range needs to stay f32.

**Decided 2026-12-13 (the maintainer): `auto` stays f16 for Gemma 3 4B, and this section is the family's disclosure.** The
reason: the miss is one ill-conditioned row that the f32 arm under f32-size noise also fails, so it is not evidence against
the f16 cache, and f16 halves the cache (81 MB against 162 MB at depth 3,963). The registered verdict stays DOES NOT PASS.
Not taken: amending the gate for future cells (an end-of-turn cut, a noise-floor arm or a clipped KL would be a new
registration), and taking the family out of `auto` = f16.
