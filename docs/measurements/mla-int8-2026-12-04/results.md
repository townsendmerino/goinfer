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

## Results (2026-12-04, the CUDA box's CPU, branch at da704ca40, int8int8; numeric, not timed)

| arm | model | family gate: cosine, continuation | prompt set: min cosine | top-token agreement | clear positions | resident bytes |
|---|---|---|---|---|---|---|
| all int8 | V2-Lite | 0.997992, exact | **0.987482** | 231/240 | 192/192 | 15,921,660,160 |
| all int8 | Moonlight | 0.999686, exact | 0.993998 | 235/240 | 208/208 | 16,175,785,216 |
| o f32 | V2-Lite | 0.998480, exact | **0.987374** | 231/240 | 192/192 | 16,261,177,600 |
| o f32 | Moonlight | 0.999711, exact | 0.996516 | 235/240 | 208/208 | 16,515,302,656 |

I8M-G4 (two-layer slice, Mac): all int8 0.994887, 26/32, fails; o f32 0.994857, 31/32, passes.

**Verdict under the registered rule: no arm is acceptable.** Both fall below the 0.99 minimum cosine on V2-Lite's prompt
set. Neither misses a clear position (400 of 400 per arm over the two models). Keeping o f32 does not change V2-Lite's
minimum, so o is not what sets it. No bar is moved.

## Addendum, registered before running (2026-12-04): q f32 and kv-A f32

Same prompts, tokens, metrics, rule and stopping as above, for two more arms: q kept f32, and kv-A kept f32. Each also
runs both family gates; I8M-G4 already reads 30/32 (q f32) and 29/32 (kv-A f32). The harness now also prints every
position whose cosine is below 0.99.

## Results: q f32 and kv-A f32 (same day, same box; CPU boost was off, which these numeric readings do not depend on)

| arm | model | family gate: cosine, continuation | prompt set: min cosine | top-token agreement | clear positions | resident bytes |
|---|---|---|---|---|---|---|
| q f32 | V2-Lite | 0.998750, exact | 0.993414 | 234/240 | **191/192** | 16,430,936,320 |
| q f32 | Moonlight | 0.999721, exact | 0.996000 | 234/240 | 208/208 | 16,685,061,376 |
| kv-A f32 | V2-Lite | 0.999084, exact | 0.991133 | 233/240 | 192/192 | 16,017,149,440 |
| kv-A f32 | Moonlight | 0.999685, exact | 0.996829 | 234/240 | 208/208 | 16,271,274,496 |

I8M-G4: q f32 30/32; kv-A f32 29/32 (cosine 0.994850). q f32 misses one clear position (V2-Lite, top-two gap 0.78).

**Verdict: kv-A f32 is the only acceptable arm, and ships.** An int8 MLA load keeps kv-A and kv-B f32 and holds q (or the
q-LoRA pair) and o as int8. Against all-f32 MLA that is 848 MB less resident on either model; all int8 would be 944 MB.
No mechanism is known for which projection sets the minimum cosine. Not measured: CPU decode speed with this set, GPU
backends on a real checkpoint, and Bailing (`bailing_hybrid`), whose MLA layers take the same default and which has no
real-checkpoint gate.

**On the shipped default** (e3abf6f5a, the CUDA box): `TestDeepseekV2LiteReal_gate` cosine 0.999084 and
`TestDeepseekMoonlightReal_gate` cosine 0.999685, continuations exact; `TestDeepseekGGUFReal_gate` passes;
`TestMLAResidentParityCUDA` (tiny fixture) passes. On the Mac, the Metal MLA tests on the tiny fixtures pass.
