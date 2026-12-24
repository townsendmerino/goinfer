# Block attention for int4 prefill on WebGPU (2026-12-23)

<!-- citations-at: ff8ab5f47 -->

**Answer: block attention passed its accuracy gate for text prompts on NVIDIA over Vulkan and on Metal, and is the default there for text
models. A 1,052-token prefill on an RTX 2070 SUPER is 1.73× as fast on the 0.5B, 1.50× on the 1.5B and 1.32× on the 7B; on an M1 Pro,
1.23× on the 0.5B and 1.10× on the 1.5B. It missed the gate for image prompts, so models that take images or audio keep the per-row
kernel.**

Prefill attention used to give each prompt row a workgroup of its own, so every row read the whole KV cache from storage again.
`backend/webgpu/internal/wgsl/attn_row_block.go:AttnRowBlockShaderWGSL` serves up to 16 rows a workgroup, 128 keys at a time, and one
read of a key or value serves them all. It rounds differently from the per-row kernel, so it needed a gate.

It runs in int4 prefill over an f32 KV cache, on full-attention layers with heads of 16 to 128 floats in steps of 16. `--kv f16`,
`--kv i8`, sliding-window layers and wider heads keep their kernels, and so do models that take images or audio and every other
adapter.

## Fidelity

Qwen2.5 0.5B Instruct at int4 against the same checkpoint in float32 on the CPU, as the [registration](registration.md) sets out: 200
prompts, 6,400 positions. Differences are candidate minus exact.

| Pooled, graded | RTX 2070 SUPER, Vulkan | M1 Pro, Metal | Limit |
|---|---|---|---|
| Top-1 agreement, candidate / exact | 79.38% / 78.80% | 78.86% / 79.20% | |
| Difference (lower bound) | +0.58 (+0.07) | −0.34 (−0.87) | bound at least −2.00 |
| Mean KL ratio (upper bound) | 1.012 (1.022) | 0.999 (1.013) | bound at most 1.100 |
| Hard flips, candidate / exact | 571 / 589 | 590 / 579 | exact plus twice its square root |
| Difference by length: 360-440 rows / 960-1,100 / 3,000-3,900 | −0.85 / +1.25 / +1.46 | −0.36 / −0.85 / +0.26 | none below −2.00 |
| Verdict | pass | pass | |

The Metal run stopped five times, to leave the machine's memory to other work, and resumed from its log each time.

**Pilots.** With the planted defect the candidate failed on both adapters, as registered: −8.20 points and 44 hard flips against 23 on
the RTX 2070 SUPER, −8.20 points and 46 against 25 on the M1 Pro.

## Speed

Whole prompt passes in process, the two kernels alternating, 10 pairs a row unless it says otherwise, random token ids, Qwen2.5-Coder
Instruct Q4_K_M, f32 KV, checkpoints on local NVMe or the internal SSD. Medians in milliseconds. Both columns have the
[staged int4 product](../webgpu-prefill-staging-2026-12/README.md).

| Adapter | Model | Tokens | Per row | Block | Ratio | Pairs won |
|---|---|---|---|---|---|---|
| RTX 2070 SUPER, 8 GB, Vulkan | 0.5B | 64 | 17.1 | 16.9 | 1.01× | 10/10 |
| | | 256 | 34.6 | 29.1 | 1.19× | 10/10 |
| | | 1,052 | 215.9 | 125.0 | 1.73× | 10/10 |
| | | 2,048 | 602.4 | 250.3 | 2.43× | 10/10 |
| | 1.5B | 64 | 35.2 | 34.9 | 1.01× | 9/10 |
| | | 256 | 94.2 | 83.9 | 1.12× | 10/10 |
| | | 1,052 | 548.7 | 366.5 | 1.50× | 10/10 |
| | | 2,048 | 1,425.5 | 715.6 | 1.99× | 10/10 |
| | 7B | 256 | 342.0 | 316.4 | 1.08× | 6/6 |
| | | 1,052 | 1,838.7 | 1,394.5 | 1.32× | 6/6 |
| M1 Pro, 16 GB, Metal | 0.5B | 64 | 130.5 | 123.1 | 1.06× | 9/10 |
| | | 256 | 228.4 | 206.7 | 1.11× | 10/10 |
| | | 1,052 | 1,028.1 | 837.5 | 1.23× | 10/10 |
| | | 2,048 | 2,240.4 | 1,574.8 | 1.42× | 10/10 |
| | 1.5B | 64 | 250.5 | 248.8 | 1.01× | 7/10 |
| | | 256 | 560.5 | 539.7 | 1.04× | 10/10 |
| | | 1,052 | 2,511.4 | 2,282.5 | 1.10× | 10/10 |
| | | 2,048 | 5,168.9 | 4,360.7 | 1.19× | 10/10 |

The 1-minute load at the start was 0.5 to 1.7 on the RTX 2070 SUPER (driver 620.70.06, power limit 235 W) and 0.9 to 2.1 on the M1 Pro.
The 7B does not fit on the M1 Pro and was not run there.

## Short prompts on a long conversation

A block of 16 rows gives the GPU a sixteenth of the workgroups, which is too few when only some rows are new. So a pass of 32 rows
or fewer goes in blocks of 4, one of fewer than 128 in blocks of 8, and a longer one in blocks of 16
(`backend/webgpu/internal/wgsl/attn_row_block.go:AttnRowBlockForm`). Every size gives the same bits. The cut-offs come from
`raw/vulkan-nvidia-block-sizes.log`; with blocks of 16 at every length, one token after 6,144 on the 1.5B took 77 ms.

Tokens added to a cached conversation, 10 pairs a row, medians in milliseconds:

| Already cached | Added | 0.5B, per row → block | Ratio | 1.5B, per row → block | Ratio |
|---|---|---|---|---|---|
| **RTX 2070 SUPER** | | | | | |
| 1,024 | 1 | 11.4 → 11.8 | 0.97× | 14.5 → 17.2 | 0.85× |
| | 16 | 20.1 → 19.2 | 1.04× | 47.4 → 44.7 | 1.06× |
| | 64 | 31.4 → 22.0 | 1.45× | 63.8 → 42.8 | 1.49× |
| 6,144 | 1 | 12.7 → 23.9 | 0.53× | 20.6 → 37.2 | 0.55× |
| | 16 | 38.3 → 32.4 | 1.18× | 83.6 → 66.0 | 1.27× |
| | 64 | 100.9 → 41.8 | 2.41× | 206.5 → 76.7 | 2.69× |
| **M1 Pro** | | | | | |
| 1,024 | 1 | 96.4 → 99.7 | 0.99× | 155.6 → 164.7 | 0.96× |
| | 16 | 117.2 → 124.9 | 0.95× | 234.1 → 241.1 | 0.98× |
| | 64 | 149.5 → 146.1 | 1.03× | 288.5 → 289.3 | 1.01× |
| 6,144 | 1 | 102.0 → 147.7 | 0.72× | 159.5 → 247.2 | 0.65× |
| | 16 | 153.5 → 176.3 | 0.88× | 292.3 → 336.8 | 0.87× |
| | 64 | 298.6 → 270.4 | 1.10× | 522.9 → 487.2 | 1.07× |

A few tokens on a long conversation are still slower, once a turn: by up to 17 ms on the RTX 2070 SUPER for one token, and on the M1 Pro
by up to 88 ms for one and 45 ms for 16. They cannot take the per-row kernel: a cached row's bits would then depend on how the prompt was
cut.

## Queued work

On the RTX 2070 SUPER, nonstop prefill with this kernel ran at full speed for about 14 s and then fell to about a quarter of it for up
to 11 s at a time. Each line is one process, the 7B at 2,048 tokens, pass after pass:

| Submissions in flight | Seconds a pass |
|---|---|
| no limit | 2.7 2.7 2.7 2.7 2.7 **11.0** 2.7 **6.1 7.9** 2.7 **9.1 5.2** 2.7 **11.8** |
| no limit | 2.7 2.7 2.8 2.7 2.7 **9.9** 2.7 **6.6 8.4** 2.7 **9.9 5.5** |
| no limit | 2.7 2.7 2.7 2.7 2.7 2.7 **11.8** 2.8 2.7 **11.0** 2.7 **6.1** |
| 8 | 2.7 **6.3 5.0** 2.7 2.7 **9.0** 2.7 **6.3 7.9** 2.7 2.7 **9.5 4.6** 2.7 |
| 4 | **8.1** 2.7 2.7 2.7 2.7 2.7 2.7 **8.1** 2.7 **6.7** 2.9 **12.6 4.9 3.3** |
| 1 | 2.9 2.7 3.1 2.7 2.7 2.7 2.7 2.7 2.7 2.7 2.7 2.7 2.7 2.7 |
| 1 | 2.7 3.4 2.8 2.7 2.7 2.7 2.7 2.7 2.7 2.7 2.7 2.7 |
| 1 | 2.9 2.7 2.7 2.7 2.7 2.7 2.7 2.7 2.7 2.8 2.8 2.8 |

So `backend/webgpu/internal/kernels/prefillpass.go:prefillPass.flushPasses` waits for the previous submission before it returns, on every
adapter: one submission runs while the next is encoded. The code as it ships ran 14 passes in 2.71 to 2.79 s. On Metal the wait costs
1.5% at most: 0.985× to 1.01× over eight cells of 10 pairs in two sessions, the 0.5B and the 1.5B at 256 and 1,052 tokens with the block
kernel (M1 Pro).

The cause is not known. While it is slow the card's power falls, its memory utilisation rises and its clocks stay up. A process that
first compiled and ran several kernels in turn did not show it at any limit, so each line above had a process to itself.

## Image turns

**The gate was missed on KL, so an image turn keeps the per-row kernel.** On Vulkan a Qwen-VL image turn's prefill runs on the device and
would take this attention, so its own gate was repeated on the RTX 2070 SUPER with every layer on the block kernel:
`backend/webgpu/mrope_fidelity_test.go:TestS12MRoPEFidelity`, 49 prompts, 1,568 positions, prompt-set hash
`7dc0e317583ac499c35715f812e00f28cfd076ed5b7dfc85a47c28a027a96bcd`. The exact arm is the CPU's int4 image prefill.

| Pooled | Block attention | Limit |
|---|---|---|
| Top-1 agreement, candidate / exact | 92.60% / 92.35% | |
| Difference (lower bound) | +0.26 (−0.52) | bound at least −2.00 |
| Mean KL ratio (upper bound) | 1.027 (**1.139**) | bound at most 1.100 |
| Hard flips, candidate / exact | 61 / 58 | exact plus twice its square root |

The estimate is inside the bar and its bound is not: the gate does not show harm, and it does not rule out a KL 10% higher. Per the
registration that is a miss. The per-row kernel with in-order sums passed this gate on
[2026-12-22](../webgpu-prefill-inorder-2026-12/README.md), and it is what an image turn runs.

`backend/webgpu/residency_build.go:takesMediaRows` decides by model, not by turn, because a text turn may extend rows an image turn
cached, and those rows must not depend on which came first. So a text prompt to a vision model is not faster either. Voxtral and
Qwen3-ASR keep the per-row kernel as well: no gate has read an audio prompt.

## Memory and portability

No new buffer. 8,512 bytes of workgroup memory and 64 threads, both inside the WebGPU defaults. Plain WGSL, no optional feature.
No AMD card was tested, and this kernel is off on AMD and Intel.

## Raw data

- `raw/gate-vulkan.log`, `raw/positions-vulkan.jsonl.gz`, `raw/gate-metal.log`, `raw/positions-metal.jsonl.gz`: the pilots and the gates.
- `raw/gate-image-vulkan.log`, `raw/positions-image-vulkan.jsonl.gz`: the image gate.
- `raw/vulkan-nvidia.log`: the speed and follow-up tables and the shipped code's nonstop run. `off` is the per-row kernel, `on` the
  block kernel, and `16@1024` is 16 rows after 1,024 cached.
- `raw/metal-m1-pro.log`: the same tables on the M1 Pro.
- `raw/vulkan-nvidia-block-sizes.log`: blocks of 2, 4, 8 and 16 rows against the per-row kernel.
- `raw/nonstop-7b-limits-1.log`, `raw/nonstop-7b-limits-2.log`: the queue limits. `@4` is a limit of four.
- `raw/metal-submission-limit.log`: the wait on Metal, two sessions. `off` queues a whole pass at once, `on` waits as shipped.
