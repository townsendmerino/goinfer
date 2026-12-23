# Faster int4 prefill sums on WebGPU (2026-12-22)

**Answer: the in-order sums pass, the eight-row attention is parked.** `in-order` passed its fidelity gate on both adapters and is
faster on both, so by the registration it goes to the maintainer as a possible default. `in-order+rows` passed on Metal and missed on
Vulkan by one interval bound (−2.10 points against −2.00), which the registration calls ambiguous. No prompt was added after a reading.

Two forms of the batched int4 prefill were graded against the shipped one, as the [registration](registration.md) sets out.

- **`in-order`** adds a row's group sums in index order, not in the order of the decode kernel's reduction tree.
- **`in-order+rows`** does that and serves eight query rows a workgroup in prefill attention.

Neither gives the row-by-row walk's bits. Both are off in the code.

## Fidelity

Qwen2.5 0.5B Instruct at int4 against the same checkpoint in float32 on the CPU: 64 prompts, 2,048 positions, prompt-set hash
`385f55e6c01d14c964d1ba3b8382abc32797cdda5d95a1b2ac61052d1dd8a663`. Differences are candidate minus exact.

| Pooled, graded | Vulkan, `in-order` | Metal, `in-order` | Vulkan, `in-order+rows` | Metal, `in-order+rows` | Limit |
|---|---|---|---|---|---|
| Top-1 agreement, candidate / exact | 79.10% / 79.74% | 79.00% / 79.00% | 78.42% / 79.74% | 79.93% / 79.00% | |
| Difference (lower bound) | −0.63 (−1.46) | 0.00 (−0.79) | −1.32 (**−2.10**) | +0.93 (−0.01) | bound at least −2.00 |
| Mean KL ratio (upper bound) | 1.022 (1.047) | 1.002 (1.022) | 1.013 (1.035) | 1.002 (1.029) | bound at most 1.100 |
| Hard flips, candidate / exact | 168 / 153 | 158 / 168 | 174 / 153 | 160 / 168 | exact plus twice its square root |
| Verdict | pass | pass | **fail, agreement bound only** | pass | |

Vulkan is an RTX 2070 SUPER (driver 620.70.06); Metal is an M1 Pro (macOS 26.7.3).

**By prompt length, not graded.** `in-order` read −0.49 points on the short prompts and −0.78 on the long ones on Vulkan, and +0.20
and −0.20 on Metal. `in-order+rows` read −1.86 and −0.78 on Vulkan, and +0.39 and +1.46 on Metal.

**Pilots.** With the last eight rows reversed, both candidates failed on both adapters, as registered. On Vulkan `in-order` read −6.25
points with 42 hard flips against 30. On Metal it read −6.64 points with 40
against 24.

Per-position data: `raw/positions-vulkan.jsonl.gz`, `raw/positions-metal.jsonl.gz`.

## Speed

Whole prompt passes in process, 10 pairs a row in alternating order, random token ids, Qwen2.5-Coder 1.5B Q4_K_M, f32 KV,
checkpoints on local NVMe or internal SSD. Medians.

| Adapter | Tokens | Exact, ms | `in-order`, ms | Ratio | Pairs won | `in-order+rows`, ms | Ratio | Pairs won |
|---|---|---|---|---|---|---|---|---|
| RTX 2070 SUPER, Vulkan | 1,052 | 1,520 | 566 | 2.69× | 10/10 | 456 | 3.34× | 10/10 |
| | 4,096 | 7,851 | 4,653 | 1.69× | 10/10 | 3,296 | 2.38× | 6/10 |
| M1 Pro, Metal | 1,052 | 4,726 | 4,198 | 1.13× | 10/10 | not timed | | |

At 4,096 tokens `in-order+rows` was unsteady: its slowest pass took 11.9 s, and its mean gain was 1.26×. On NVIDIA every arm compiles
without wgpu's loop counters. The 1-minute load at the start was 0.7 and 0.6 on the NVIDIA machine, and 3.3 and 2.2 on the Mac. In one
process, the build made second can prefill up to 4% faster whatever it contains, so the Mac row takes five pairs from each build order.
The NVIDIA rows use one order; their gains are far larger than that. No Intel or AMD card was timed with these final kernels.

**Memory.** No new buffer for `in-order`. **Portability.** Plain WGSL: no optional feature and no raised limit.

## What is left to decide

Turning `in-order` on means a batched prefill no longer gives the row-by-row walk's bits. `TestPrefillInt4_matchesWalk` would have to
become the tolerance check `TestPrefillFast_nearWalk` already makes. A cached prefix holds rows that were decoded as well as rows that
were prefilled, so a prompt continued from one could differ in its low bits from the same prompt answered cold. The gain is large on
NVIDIA and small on Metal, and the maintainer chooses the adapters.
