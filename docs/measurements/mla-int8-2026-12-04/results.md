# int8 MLA turned on: which projections, 2026-12-04

Turning int8 MLA on is decided (maintainer, 2026-12-04). This settles which of q, kv-A and o are held int8.

## Registration (written before the full-model runs)

**Already read.** On the two-layer V2-Lite slice (`TestMEM11_mlaInt8FidelitySlice`, I8M-G4; bar cosine 0.99, argmax 28/32):
all int8 0.994887 and 26/32, **fails** (0.997303 and 31/32 on the tree before the DeepSeek YaRN attention-scale fix); with
one projection kept f32: o 31/32, q 30/32, kv-A 29/32. Every disagreement is at an f32 top-two gap of 0.33 or less.

**Arms.** All int8, and o kept f32, each against all f32, int8int8, CPU, on DeepSeek V2-Lite and Moonlight-16B.

**Metric.** 12 prompts fixed in the script (`scripts/mla_int8_promptset.py`); the f32 arm decodes 20 greedy tokens from each and
every arm is fed the same tokens. Per arm and model: minimum logit cosine, top-token agreement over all positions, and
agreement over **clear** positions (f32 top-two gap of at least 0.5).

**Rule.** An arm is acceptable if it passes I8M-G4 and both family gates at their unchanged bars, and on both models has
minimum cosine of at least 0.99 and agrees at every clear position. Ship the acceptable arm that saves the most memory
(all int8 fails I8M-G4, so it can only be reported, not shipped under this rule). If no arm is acceptable, stop and report;
no bar is moved.

**Stopping.** One run per arm and model (the CPU forward is deterministic within a build). Not timed.
