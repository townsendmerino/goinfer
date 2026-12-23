# Four rows a workgroup in WebGPU's int4 decode product (2026-12-22)

**Answer: not adopted.** Serving four output rows a workgroup gives the one-row kernel's bits, and it is faster on one model of the
three tried. It is slower on the 7B, where decode has the most to gain.

RTX 2070 SUPER, Vulkan, driver 620.70.06, int4, f32 KV, whole decode tokens in process, random token ids, checkpoints on local NVMe.
Both arms compile without wgpu's loop counters. Medians, in ms.

| Model | Depth | One row | Four rows | Ratio | Matched comparisons won |
|---|---|---|---|---|---|
| Qwen2.5-Coder 0.5B Q4_K_M | 128 | 2.562 | 2.573 | 0.993× | 3/12 |
| | 2,048 | 3.779 | 3.793 | 0.996× | 3/12 |
| Qwen2.5-Coder 1.5B Q4_K_M | 128 | 4.704 | 4.532 | 1.038× | 12/12 |
| | 2,048 | 7.037 | 6.860 | 1.027× | 12/12 |
| Qwen2.5 7B Instruct Q4_K_M | 128 | 12.706 | 13.205 | 0.962× | 0/4 |
| | 2,048 | 15.877 | 16.385 | 0.969× | 0/4 |

The 0.5B and 1.5B ran in six processes each, with the builds made in every order, and a build is compared with the other at the same
position. The 7B does not fit twice on the card, so each build ran alone in two processes, in A B B A order. Load at the start was
between 0.6 and 6.1. Prefill does not use this kernel, and it did not change (0.999× and 1.002×).

An earlier prototype read 0.88× on an M1 Pro. Nothing was timed on Intel or AMD.

**Why no per-model switch.** The ratio does not follow the model's width (896, 1,536 and 3,584), and nothing found so far explains it.
A rule fitted to one model out of three would be a guess.
