# PT3: the CPU f16 KV cache's fidelity on more families (registered 2026-12-12, before any run)

**Status: REGISTERED, before any run.**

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
