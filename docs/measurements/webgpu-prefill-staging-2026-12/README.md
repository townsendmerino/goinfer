# The int4 prefill product with its operands staged once (2026-12-23)

<!-- citations-at: 41898f0b4 -->

**Answer: the staged product replaces the old one on Metal and NVIDIA. Its output is bit-identical there and a whole prefill is 1.39× to
1.61× faster on an M1 Pro and 1.03× to 1.11× faster on an RTX 2070 SUPER. Intel runs it with index-order sums, which are not
bit-identical: 1.49× to 1.80× faster from 64 tokens up.**

The tiled int4 product used to convert each operand every time a dot product read it. It now converts an operand once, as it is
staged into workgroup memory, in one of two forms:

- **f16 pairs** (Metal), which hold every int8 and nibble value exactly;
- **packed bytes** (adapters with a fast integer dot, NVIDIA among them), with two weight groups staged between barriers.

It also reads activations and weights sixteen bytes at a time. `backend/webgpu/internal/wgsl/gemm_w4_form.go` generates both.

## Speed

Whole prompt passes in process, old and new alternating, random token ids, Qwen2.5-Coder Instruct Q4_K_M, f32 KV, checkpoints on
the internal SSD or local NVMe. Medians in milliseconds. Every pass gave the old kernel's logits bit for bit.

| Adapter | Model | Tokens | Old | New | Ratio | Pairs won |
|---|---|---|---|---|---|---|
| M1 Pro, 16 GB, Metal | 0.5B | 256 | 335.2 | 233.0 | 1.45× | 10/10 |
| | | 1,052 | 1,436.3 | 1,034.3 | 1.39× | 10/10 |
| | 1.5B | 256 | 913.2 | 568.3 | 1.61× | 10/10 |
| | | 1,052 | 4,057.5 | 2,539.3 | 1.60× | 10/10 |
| RTX 2070 SUPER, 8 GB, Vulkan | 0.5B | 256 | 38.1 | 34.9 | 1.09× | 10/10 |
| | | 1,052 | 231.1 | 218.2 | 1.06× | 10/10 |
| | | 2,048 | 619.5 | 599.8 | 1.03× | 10/10 |
| | 1.5B | 256 | 97.4 | 88.1 | 1.11× | 10/10 |
| | | 1,052 | 567.6 | 523.7 | 1.08× | 10/10 |
| | | 2,048 | 1,443.0 | 1,382.2 | 1.05× | 9/10 |
| | 7B | 1,052 | 2,033.9 | 1,857.6 | 1.10× | 6/6 |

The 1-minute load at the start was 3.8 and 2.6 on the Mac, on mains power, and under 0.8 on the NVIDIA machine (driver 620.70.06,
power limit 235 W). The NVIDIA rows are from the commit before the last edit, which only removed a loop that ran once.

**Other adapters.** An adapter with a fast integer dot and no in-order sums takes the packed form in the old order. Forced on the
NVIDIA card, it ran level with the old kernel (1.007× over 8 pairs), and so did the unpacked form (1.001×). No AMD card was tested.

**Intel.** On an Iris Plus 645 (0.5B, 128 tokens, three pairs) the f16 form in the shipped order was slower than the shipped kernel,
0.95×. In index order it was 1.64× faster. Index order rounds differently; it has since
[passed its accuracy gate and become the default there](../webgpu-prefill-inorder-2026-12/README.md), with timings in 6 pairs a row.

**Memory.** No new buffer. At most 16,384 bytes of workgroup memory and 256 threads, the WebGPU defaults. No optional feature.

## Why the integer form keeps 256 threads

The same packed form with 128 threads, each computing an 8×4 block, was faster on NVIDIA in short runs (1.13× to 1.19×), but not
under sustained load. After 5 to 10 seconds of nonstop prefill, passes on the 1.5B at 2,048 tokens took 3.5 or 5.7 s instead of
1.3 s. Clocks stayed at full speed and power fell from about 225 W to 155 W. With 1.5 s idle, or 400 decoded tokens, before each
pass, no pass was slow.

The shipped 256-thread form ran 32 passes nonstop in 1.35 to 1.41 s each, with one of 1.74 s. On the 7B at 2,048 tokens it ran 10
passes nonstop in 4.74 to 4.75 s, against 5.05 to 5.07 s for the old kernel. The cause of the slow state is not known.

## Raw data

`raw/metal.log`, `raw/vulkan-nvidia.log` and `raw/vulkan-nvidia-7b-nonstop.log` hold the tables above. `raw/stall-128-threads.log`
and `.smi` hold a run that stalled, with the card sampled every 50 ms; `raw/nonstop-256-threads.log` and `.smi` hold the shipped
form's nonstop run. In the logs `old` and `new` are the two kernels, except that `new` in the stalled run is the 128-thread packed
form.
