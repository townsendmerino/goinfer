# Split-KV decode attention on WebGPU (2026-12-22)

*Later: a [larger gate](../webgpu-larger-gates-2026-12/README.md) on new prompts passed on both adapters, and the lane is the default on
Metal and on NVIDIA through Vulkan since 2026-12-23. This page is the first gate's record.*

**Answer: parked.** Splitting a head's keys over 32 workgroups makes deep decode faster on all three adapters tried. Its fidelity
gate passed on Vulkan and missed on Metal by one interval bound: top-1 agreement's lower bound read −2.13 points against a limit
of −2.00. The [registration](registration.md) calls a miss on an interval bound alone ambiguous, and an ambiguous result parks the
lane. No prompt was added after a reading.

## Speed

Whole decode tokens in process, the lane against the exact kernel, 10 pairs a row in alternating order, random token ids, int4,
f32 KV, checkpoints on local NVMe or internal SSD. Medians.

| Adapter | Model | Depth | Exact, ms | Split, ms | Ratio | Pairs won |
|---|---|---|---|---|---|---|
| RTX 2070 SUPER, Vulkan, driver 620.70.06 | Qwen2.5-Coder 1.5B Q4_K_M | 128 (forced) | 5.627 | 5.631 | 0.999× | 2/10 |
| | | 2,048 | 8.090 | 6.548 | 1.236× | 10/10 |
| | | 8,192 | 15.665 | 9.720 | 1.612× | 10/10 |
| M1 Pro, Metal, macOS 26.7.3 | Qwen2.5-Coder 1.5B Q4_K_M | 2,048 | 24.177 | 22.806 | 1.060× | 10/10 |
| | | 8,192 | 35.300 | 27.011 | 1.307× | 10/10 |
| Intel Iris Plus 645, Vulkan | Qwen2.5 0.5B | 2,048 | 155.496 | 126.633 | 1.228× | 10/10 |

The 1-minute load at the start was 0.4 on the NVIDIA machine, 3.7 on the Mac and 0.1 on the Intel laptop. No AMD card was available.
The lane is built with a floor of 2,048 keys, so the 128 row is below the depth where it would run.

**Memory.** About 200 KB of scratch a runner on the 1.5B (12 heads × 32 parts × 130 floats), and none when the cache holds fewer
than 2,048 rows. **Dispatches.** One more a layer past 2,048 keys.

## Fidelity

Qwen2.5 0.5B Instruct at int4 against the same checkpoint in float32 on the CPU: 40 prompts, 1,280 positions, prompt-set hash
`049d2a1f3f478d3876d10415d7e5ddca364208dfb70c9e2156385bdeba302802`. The differences are split minus exact.

| Pooled, graded | Vulkan (RTX 2070 SUPER) | Metal (M1 Pro) | Limit |
|---|---|---|---|
| Top-1 agreement, split / exact | 84.45% / 84.84% | 83.67% / 84.92% | |
| Difference (lower bound) | −0.39 (−1.51) | −1.25 (**−2.13**) | bound at least −2.00 |
| Mean KL ratio (upper bound) | 1.006 (1.027) | 0.985 (1.007) | bound at most 1.100 |
| Hard flips, split / exact | 78 / 79 | 84 / 72 | exact plus twice its square root |
| Verdict | pass | **fail, agreement bound only** | |

**By prompt length, not graded.** On Vulkan the eight prompts of about 5,230 rows read −2.73 points (lower bound −6.02), while the 32
of about 2,440 rows read +0.20. On Metal it is the other way round: −0.39 on the long prompts and −1.46 on the short ones. Eight
prompts are too few to say whether depth matters.

**Pilots.** With the candidate fed the previous token, both adapters failed all three bars, as registered (hard flips 256 against 19
on Vulkan and 254 against 14 on Metal).

Per-position data: `raw/positions-vulkan.jsonl.gz`, `raw/positions-metal.jsonl.gz`.

## What is left to decide

The kernel, its tests and this gate are on the branch, and nothing on `main` uses them. The maintainer can leave it parked, or
register a new gate with a new prompt set and a sample size worked out for a true difference of about one point. These 40 prompts
cannot be extended or graded again.
