# Faster int4 prefill sums on WebGPU (2026-12-22)

*Later: eight-row attention passed a [larger gate](../webgpu-larger-gates-2026-12/README.md) on NVIDIA. This page is the first gate's
record.*

**Answer: the in-order sums pass and are the default on NVIDIA and Metal, and since 2026-12-23 on [Intel](#intel-2026-12-23); the
eight-row attention is parked.** `in-order` passed its fidelity gate on both adapters and is faster on both. The maintainer chose it for
both on 2026-12-22, because the gate found no loss on either and it costs no memory. `in-order+rows` passed on Metal and missed on Vulkan
by one interval bound (−2.10 points against −2.00), which the registration calls ambiguous. No prompt was added after a reading.

Two forms of the batched int4 prefill were graded against the shipped one, as the [registration](registration.md) sets out.

- **`in-order`** adds a row's group sums in index order, not in the order of the decode kernel's reduction tree.
- **`in-order+rows`** does that and serves eight query rows a workgroup in prefill attention.

Neither gives the row-by-row walk's bits. The eight-row kernel is not in the tree; it is at commit `f842761d6`.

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
process, the arm built second can prefill up to 4% faster whatever it contains, so the Mac row takes five pairs from each build order.
The NVIDIA rows use one order; their gains are far larger than that. No Intel or AMD card was timed with these final kernels.

**Memory.** No new buffer for `in-order`. **Portability.** Plain WGSL: no optional feature and no raised limit.

## What the default changes

**The form that ships.** `w4InOrderFor` names the adapters. There a pass of 16 rows or fewer also sums in index order, with its own
kernel, `GemmRowsW4A8InOrderShaderWGSL`. Without it a prompt cut into passes would mix two orders, and its rows would depend on where it
was cut. The two kernels give each other's bits (`TestW4InOrder`), and a prompt's K/V is the same however it is cut
(`TestKV0_prefillInvariance_tiny`, and `_real1p5B` on the 1.5B).

**The gate, repeated on that form** (the registration's addendum):

| Pooled, graded, 64 prompts | Vulkan | Metal | Limit |
|---|---|---|---|
| Top-1 agreement, candidate / exact | 79.00% / 79.74% | 78.96% / 79.00% | |
| Difference (lower bound) | −0.73 (−1.62) | −0.05 (−0.76) | bound at least −2.00 |
| Mean KL ratio (upper bound) | 1.023 (1.048) | 0.999 (1.018) | bound at most 1.100 |
| Hard flips, candidate / exact | 167 / 153 | 161 / 168 | exact plus twice its square root |
| Verdict | pass | pass | |

By prompt length, not graded: −0.49 points on the short prompts and −0.98 on the long ones on Vulkan, +0.20 and −0.29 on Metal. The
pilots failed again on both: −6.25 points on Vulkan and −6.64 on Metal. Per-position data:
`raw/positions-shipped-vulkan.jsonl.gz`, `raw/positions-shipped-metal.jsonl.gz`.

**Image turns.** On Vulkan a Qwen-VL image turn's prefill runs on the device and takes the same sums, so its own gate was repeated:
Qwen2.5-VL 3B at int4, 49 prompts, 1,568 positions, prompt-set hash
`7dc0e317583ac499c35715f812e00f28cfd076ed5b7dfc85a47c28a027a96bcd`. It passed. Agreement was 92.92% against 92.35% for the CPU's image
prefill, +0.57 points (bound −0.23); the mean KL ratio was 0.993 (bound 1.089) and hard flips 55 against 58. Per-position data:
`raw/positions-image-vulkan.jsonl.gz`. On Metal that prefill runs on the CPU, so it is unchanged.

**A prefilled row is no longer a decoded row's bits.** The resident reports the batched pass as its own kernel class, as Metal's and
CUDA's residents do, so a cached prefix is shared only with a prompt that would have written the same rows. Batched prefill against the
walk is now a tolerance check (`TestPrefillInOrder_nearWalk`); `TestPrefillInt4_matchesWalk` holds the exact order, which every other
adapter still runs.

**Follow-up turns.** Qwen2.5-Coder 1.5B, 1,024 tokens already in the cache, 10 pairs a row, medians. A follow-up of fewer than 8 tokens
used to be decoded a token at a time. It now takes the batched pass, so that its rows are the ones a cold prompt would write.

| Added tokens | RTX 2070 SUPER, before → now, ms | Ratio | M1 Pro, before → now, ms | Ratio |
|---|---|---|---|---|
| 1 | 5.8 → 13.8 | 0.42× | 21.9 → 131.6 | 0.17× |
| 4 | 21.3 → 20.4 | 1.05× | 77.6 → 150.0 | 0.52× |
| 7 | 36.3 → 28.3 | 1.28× | 133.7 → 169.1 | 0.79× |
| 8 | 32.5 → 30.2 | 1.07× | 211.7 → 175.2 | 1.21× |
| 16 | 53.9 → 48.8 | 1.11× | 330.8 → 230.5 | 1.44× |
| 17 | 95.4 → 45.3 | 2.11× | 415.8 → 372.4 | 1.12× |
| 64 | 117.5 → 68.1 | 1.73× | 458.5 → 414.9 | 1.11× |

Every pair went the way its median did. "Before" is the exact order with the old route. The NVIDIA figures repeat within 2% with the two
arms built in the other order; the Mac's follow-up rows were read in one build order only.

**Whole prompts on the form that ships.** RTX 2070 SUPER: 1,467 → 564 ms at 1,052 tokens (2.60×) and 8,040 → 4,731 ms at 4,096 (1.70×),
10 of 10 pairs each, and 2.62× and 1.72× in the other build order. M1 Pro: 4,487 → 3,988 ms at 1,052 (1.13×), 5 of 5 pairs in each build
order. The 1-minute load at the start was 3.2 and 0.8 on the NVIDIA machine, and 3.9 and 2.0 on the Mac.

**Not checked.** The text gate read one small model. No AMD card ran it, so AMD keeps the exact sums. Intel ran it later (next section).

## Intel (2026-12-23)

**In-order sums passed the same gate on an Intel Iris Plus 645 (Vulkan), and the maintainer made them the default there on 2026-12-23,
because the gate found no loss and they let Intel run the faster staged product.** The candidate used the staged form of the tiled
product, whose bits every in-order form shares.

| Pooled, graded, 64 prompts | Intel, `in-order` | Limit |
|---|---|---|
| Top-1 agreement, candidate / exact | 79.05% / 78.96% | |
| Difference (lower bound) | +0.10 (−0.68) | bound at least −2.00 |
| Mean KL ratio (upper bound) | 1.008 (1.028) | bound at most 1.100 |
| Hard flips, candidate / exact | 171 / 184 | exact plus twice its square root |
| Verdict | pass | |

By prompt length, not graded: +0.29 points on the short prompts and −0.10 on the long ones. The pilot failed, as registered: −6.25
points, a KL ratio of 3.003 and 44 hard flips against 31. Per-position data: `raw/positions-intel.jsonl.gz`.

**Speed.** Whole prompt passes in process, 6 pairs a row in alternating order, random token ids, Qwen2.5-Coder Instruct Q4_K_M at int4,
f32 KV, checkpoints on the internal SSD, 16 GB of shared memory, Mesa 26.0.8. Medians in milliseconds. "Before" is the decode kernel's
order with the product Intel ran until now. The 1-minute load at the start was 0.25 and 0.16.

| Tokens | 0.5B before | 0.5B now | Ratio | 1.5B before | 1.5B now | Ratio | Pairs won, each |
|---|---|---|---|---|---|---|---|
| 16 | 571 | 422 | 1.35× | 1,328 | 960 | 1.38× | 6/6 |
| 64 | 563 | 377 | 1.49× | 1,447 | 903 | 1.60× | 6/6 |
| 256 | 1,795 | 1,029 | 1.74× | 5,145 | 2,857 | 1.80× | 6/6 |
| 1,052 | 9,005 | 5,820 | 1.55× | 24,251 | 14,530 | 1.67× | 6/6 |
| 16 after 1,024 cached | 665 | 518 | 1.29× | 1,439 | 1,068 | 1.35× | 6/6 |
| 1 after 1,024 cached | 63 | 232 | 0.27× | 119 | 472 | 0.25× | 0/6 |

**One added token is slower**, once a request, for the reason it is on the other adapters: a suffix under 8 tokens used to run through
the decode kernels a row at a time, and now takes a prefill pass so that a prompt's rows never mix two kernels' bits. Raw log:
`raw/speed-intel.log`.

**Not checked on Intel.** Image prompts take the same sums there. Their gate passed on NVIDIA and was not repeated on Intel.
