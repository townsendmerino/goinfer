# Larger fidelity gates for eight-row attention and split-KV on WebGPU (2026-12-22)

**Answer: both pass.** Split-KV decode attention met every bar of the [registration](registration.md) on both adapters. The maintainer made
it the default on both, Metal and NVIDIA through Vulkan, on 2026-12-23, because it is faster on both and loses nothing the gate could
find. Eight-row prefill attention met every bar on the RTX 2070 SUPER. It is not in the tree: its code is at commit `c061f7861`. It is
slower on the M1 Pro, so it was not gated there.

Qwen2.5 0.5B Instruct at int4 against the same checkpoint in float32 on the CPU, 32 positions a prompt, new prompts throughout.
Differences are candidate minus exact, where exact gives the row-by-row walk's bits.

## Decode: split-KV, 144 prompts, 4,608 positions

| Pooled, graded | Vulkan (RTX 2070 SUPER) | Metal (M1 Pro) | Limit |
|---|---|---|---|
| Top-1 agreement, split / exact | 79.14% / 79.28% | 79.62% / 79.80% | |
| Difference (lower bound) | −0.13 (−0.75) | −0.17 (−0.73) | bound at least −2.00 |
| Mean KL ratio (upper bound) | 1.001 (1.010) | 1.008 (1.016) | bound at most 1.100 |
| Hard flips, split / exact | 455 / 446 | 422 / 424 | exact plus twice its square root |
| Difference by cell: floor / full | +0.61 / −0.87 | +0.09 / −0.43 | each at least −2.00 |
| Verdict | **pass** | **pass** | |

The 72 prompts of 4,900 to 5,600 rows read a little lower than the 72 of 2,100 to 2,700 on both adapters. The largest loss, 0.87 points on
Vulkan, has a lower bound of −1.82.

## Prefill: eight-row attention, 200 prompts, 6,400 positions, Vulkan (RTX 2070 SUPER)

| Pooled | In-order sums and eight-row attention, graded | In-order sums, today's default, not graded | Limit |
|---|---|---|---|
| Top-1 agreement, candidate / exact | 79.28% / 78.80% | 79.75% / 78.80% | |
| Difference (lower bound) | +0.48 (−0.02) | +0.95 (+0.47) | bound at least −2.00 |
| Mean KL ratio (upper bound) | 1.032 (1.045) | 1.000 (1.012) | bound at most 1.100 |
| Hard flips, candidate / exact | 561 / 589 | 549 / 589 | exact plus twice its square root |
| Difference by cell: short / long / deep | +0.31 / +0.36 / +0.83 | +0.45 / +0.85 / +1.67 | each at least −2.00 |
| Verdict | **pass** | | |

Eight-row attention's KL is about 3% higher than the exact kernels' in every cell, which today's default does not show. It is inside the
limit of 10%.

## Pilots

Eight prompts with the planted defects. Every graded candidate failed all three bars, as registered: split-KV by 75.8 points of agreement on
Metal and 79.3 on Vulkan, eight-row attention by 9.8 points on Vulkan.

## Speed

Qwen2.5-Coder 1.5B Q4_K_M at int4, f32 KV, in process, 10 pairs a row in alternating order after one discarded pair, random token ids.
Medians. Every run held the machine's timing lock alone.

**Split-KV, whole decode tokens, 16 a reading**

| Adapter | Depth | Exact, ms | Split, ms | Ratio | Pairs won |
|---|---|---|---|---|---|
| M1 Pro, Metal | 2,048 | 24.496 | 22.925 | 1.069× | 10/10 |
| | 4,096 | 27.645 | 24.324 | 1.137× | 10/10 |
| | 8,192 | 35.178 | 27.434 | 1.282× | 10/10 |
| RTX 2070 SUPER, Vulkan | 2,048 | 7.114 | 5.690 | 1.250× | 10/10 |
| | 4,096 | 9.568 | 6.712 | 1.426× | 10/10 |
| | 8,192 | 14.587 | 8.632 | 1.690× | 10/10 |

The 1-minute load at the start was 1.8 on the M1 Pro and 0.3 on the RTX 2070 SUPER's machine. An earlier run on the M1 Pro is void because
another build overlapped it; it read 1.067×, 1.175× and 1.321×.

**Eight-row attention, whole prefill, against today's default**

| Adapter | Rows | In-order, ms | With eight-row attention, ms | Ratio | Pairs won |
|---|---|---|---|---|---|
| M1 Pro, Metal | 1,052 | 4,147 | 4,513 | 0.919× | 0/10 |
| RTX 2070 SUPER, Vulkan | 1, after 1,024 cached | 13.82 | 17.48 | 0.791× | 0/10 |
| | 8, after 1,024 cached | 29.38 | 30.61 | 0.960× | 0/10 |
| | 64, after 1,024 cached | 68.47 | 54.84 | 1.248× | 10/10 |
| | 1,052 | 565.6 | 455.8 | 1.241× | 10/10 |
| | 2,048 | 1,447 | 1,019 | 1.420× | 10/10 |
| | 4,096 | 4,654 | 6,820 | 0.682× | 5/10 |

The Vulkan rows start at a 1-minute load of 2.7. A second run with the order flipped, at 0.7, gives the same picture: 0.789×, 0.958×, 1.256×,
1.246×, 1.418× and 0.689× (5/10 again). So on this card eight-row attention helps a pass of 64 to 2,048 rows, costs time on a pass of 1 or 8
rows, and is unsteady at 4,096. The cause at 4,096 was not looked for.

## How it ran

Each gate ran once on each adapter, in 12-minute holds of the machine's shared timing lock, resuming from its log. No prompt was added,
dropped or graded twice. The prompt sets' hashes match the registration. An independent recount of the raw data, with a paired bound from
the per-prompt differences, gives the same differences and bounds to 0.01 points.

The first start on Vulkan stopped before any reading: `TestAttnSplitLane_startsAtItsFloor` failed there because the two kernels agree to the
bit at the one position it looked at. The test now looks for a position where they differ, and it catches a lane that starts one token early
or late.

Machines: RTX 2070 SUPER 8 GB, driver 620.70.06, Ryzen 9 5900XT, checkpoints on local NVMe; M1 Pro 16 GB, macOS 26.7.3, internal SSD. No
Intel or AMD adapter was tried.

Per-position data: `raw/positions-split-vulkan.jsonl.gz`, `raw/positions-split-metal.jsonl.gz`, `raw/positions-rows-vulkan.jsonl.gz`,
`raw/positions-inorder-vulkan.jsonl.gz`.
