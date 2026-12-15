# Where goinfer's CPU time goes on a 4-core x86 laptop (PT13, 2026-12-15)

**This is a time breakdown per operation and kernel, on a 4-core / 8-thread Intel Core i5-8257U laptop, not the 16-core Ryzen
that measured the llama.cpp ratios.** It is not a ratio, not a peer comparison and not a published number: there is no
llama.cpp arm, and the absolute times are this laptop's. What carries over to the Ryzen is the order of the parts, and a
part's share is a guide, not a measurement, there.

**Question.** On current `main`, where does goinfer's CPU time go for the three slices the 2026-12-11 x86 comparison
([`x86-llamacpp-v0.27.0-2026-12-11`](../x86-llamacpp-v0.27.0-2026-12-11/README.md)) ranks worst: decode at depth 3,900
(the target of KS2 D, key-tiled K), decode at depth 128 (the target of KS5(c), the small q/k/v/o projections), and the first
token for a 128-token prompt (no row targets it; the worst ratio)? Asked so each row's estimate can be checked against
where the time goes now.

**Answer, in one line per slice** (Qwen2.5-Coder 1.5B Q4_K_M unless named; tables below):

- **Decode at 3,900:** the int4 weight matmuls are 55% of the token (0.5B: 62%), attention 28% (0.5B: 34%). Inside
  attention, the K.Q product that reads K is **9.7%** (0.5B: 7.4%) and the P.V product that reads V is larger, 10.8%
  (0.5B: 17.4%). KS2 D's 2026-12-01 estimate (1.159× on the 1.5B, 1.153× on the 0.5B) needs 13–14% of the token removed,
  more than the whole K.Q product takes here: **it does not hold on this box** (below).
- **Decode at 128:** the int4 matmuls are 70% and the int8 LM head 18%. The small projections are **6.3 ms of 50.6
  (12.5%)**, and they stream at 12–15 GB/s against 20–25 GB/s for the MLP and head in the same token. **KS5(c)'s mechanism
  still holds; its share of the token is larger here than the row's 8.3%, and its reachable part at this box's own rate is
  about 6%** (below).
- **First token at 128:** the int4 prompt matmul tile (`dotW4A8Tile4RowW16AVX2` and its unpack) is **90% of the wall**
  (0.5B: 84%, 7B: 96%), with all eight threads running 85% of the time. Attention is 4%, everything else under 5%
  together. The first token is the int4 prompt tile's throughput and nothing else.

## Machine and build

- **Box:** Intel Core i5-8257U (Coffee Lake, 4 cores, 8 threads, 1.4 GHz base, 3.9 GHz turbo, 1 MiB L2, 6 MiB L3,
  microcode `0xf6`) in a 13-inch Intel MacBook Pro running Linux 7.3.3; 16 GB; `intel_pstate` / `powersave`, turbo on
  (switching it off needs root), THP `madvise`, no swap. Every checkpoint read from the internal NVMe SSD. `machine.txt`.
- **Thermals:** under full load the CPU package reaches 100 °C (its limit) within about 15 s and the CPU throttles. A cell
  started only when the package was at 60 °C or below; even so, a long cell's later generations ran throttled, and those
  are read apart (§ "Thermal limit").
- **Build:** goinfer `d10c975588d1` (`origin/main` when the work started), Go 1.27.2, `GOMAXPROCS` 8 (the default).
- **The served configuration, from each model's `serve -backend cpu -ctx 4096 -quant int4` banner** (`banners/`):
  - 1.5B: `decode path: cpu (int4) [int4 layout: canonical (down, gate/up, qkv)]`, `head table: int8`, `KV f16 (requested
    auto: auto is f16 on the CPU for this family)`, weights from the sidecar
    `qwen2.5-coder-1.5b-instruct-q4_k_m.int4.cpu-amd64.v19.giw`; `fit:` 0.11 GiB KV, 1.12 GiB weights.
  - 0.5B: `int4 layout: canonical (down, embed, gate/up, lm_head, qkv)` (the int4 head, a model under 1B), `KV f16`,
    sidecar `qwen2.5-coder-0.5b-instruct-q4_k_m.int4.e4h.cpu-amd64.v19.giw`; 0.05 GiB KV, 0.33 GiB weights.
  - 7B (Qwen2.5-Coder-7B-Instruct Q4_K_M, the official single-file GGUF, SHA-256 checked): `int4 layout: canonical (down,
    gate/up, qkv)`, `head table: int8`, `KV f16`, sidecar `qwen2.5-coder-7b-instruct-q4_k_m.int4.cpu-amd64.v19.giw`;
    `fit: 4096-token cap needs 0.22 GiB KV (weights 4.44 GiB, budget 6.80 GiB, 6.58 GiB left for a request's own
    prefill)`, over the 2 GiB the plan asked for, so it was run.

## Method

The profile method of [`ks16-x86-llamacpp-2026-12-05`](../ks16-x86-llamacpp-2026-12-05/README.md) (its `run1.py` and
`analyse.py`), with this box's thread count and both phases:

- **One process of `decoder/ks0_attribution_test.go:TestKS0_attribution` a cell**, built from the commit above with
  `-tags goinfer_testhooks` and one local change, `scripts/served-options.patch` (not committed as code). The test's own
  `Options{}` is the library default: f32 KV, the weights built in the heap from the GGUF, and the int8 head on every model.
  The patch loads with the options serve resolves for the flags above (`KVPrecision` and `KVQuant` `auto`, which is f16 on
  this CPU; `ResidentContext` 4096; `EmbedInt4` with its default flag, so the int4 head on the 0.5B only), from the v19
  sidecar as serve does, and prints the KV report: `{Cache:cpu Requested:auto Delivered:f16}` in every cell.
- **Shapes, as on 2026-12-11:** greedy, 64 tokens out, a 128-token prompt 4 times in one process (first token and decode at
  128), a 3,900-token prompt once (decode at 3,900). The prompt is the test's fixed text and no prefix is reused (each
  generation's first token takes the same time). The 7B stops at 34 tokens out (end of text), above the 32-token floor.
- **Each slice as four cells, plain, traced, traced, plain**, then one `GOINFER_DECODE_TIMING` cell (the DECODE SPLIT lanes,
  not traced). Traced cells add `-test.trace` and `-test.cpuprofile`.
- **Windows:** every output line is stamped with `CLOCK_MONOTONIC`, the trace's clock. Each generation's line gives its time
  to the first token and its decode time, from which `scripts/run.py` places the prefill and decode windows.
- **Attribution (`scripts/analyse.py`):** inside a phase's windows, the number of goroutines running comes from the trace's
  state transitions; each 100 Hz CPU sample taken while n run stands for 10 ms of CPU and 10/n ms of wall, and goes to the
  first rule its stack matches. The rules are ks16's, renamed for the kernels now on the path (`leaves.txt` lists the
  leading kernels each caught). The sampled operations sum to 100–105% of a window's wall, as on 2026-12-05, so shares are
  read to the percent.
- **Two other instruments, from the same cells:** goinfer's cost counter (the per-operation `op=` lines, ms and bytes a
  token, plain cells) and the DECODE SPLIT (split cell).
- **Validity:** a traced slice counts when its traced median is within 5% of its plain median. A cell is void when the
  1-minute load at its start was above 4 (half the threads), the package was above 60 °C, the AC adapter read offline, the
  process swapped or the run failed. No headline cell was void. All work ran under the box's exclusive timing lock, and the
  analysis under the shared one.

**Trace check** (median over the slice's generations; `summary.txt`):

| slice | plain | traced | traced ÷ plain |
|---|---:|---:|---:|
| 1.5B, first token at 128 (gens 0–2) | 1,662 ms | 1,692 ms | 1.018 |
| 1.5B, decode at 128 (gens 0–2) | 50.6 ms | 50.5 ms | 0.997 |
| 1.5B, decode at 3,900 | 100.3 ms | 98.2 ms | 0.979 |
| 0.5B, first token at 128 | 511.5 ms | 516.8 ms | 1.010 |
| 0.5B, decode at 128 | 18.3 ms | 18.4 ms | 1.011 |
| 0.5B, decode at 3,900 | 27.6 ms | 27.6 ms | 1.000 |
| 7B, first token at 128 (gen 0) | 8,321 ms | 8,414 ms | 1.011 |
| 7B, decode at 128 (gen 0) | 194.9 ms | 197.4 ms | 1.013 |

## Breakdown per slice

Share of the phase's wall time, and time per token (decode) or to the first token, from the two traced cells pooled.
"Fan-out start and stop" is the scheduler's own time starting and parking workers; "attn: rest" is the attention core's
softmax row, its work-stealing loop and the score cap.

### Decode at 3,900 (KS2 D)

| operation | 1.5B share | 1.5B ms/token | 0.5B share | 0.5B ms/token |
|---|---:|---:|---:|---:|
| matmul: int4 weights | 54.6% | 53.6 | 61.8% (head included) | 17.1 |
| matmul: int8 LM head | 11.4% | 11.2 | (int4 head, above) | |
| attn: P.V product (reads V; `avAcc64Group6/7AVX8F16`) | 10.8% | 10.6 | 17.4% | 4.8 |
| **attn: K.Q product (reads K; `qkAcc64Group6/7AVX4F16`)** | **9.7%** | **9.5** | **7.4%** | **2.0** |
| fan-out start and stop | 8.1% | 7.9 | 16.9% | 4.7 |
| attn: rest | 5.0% | 4.9 | 6.8% | 1.9 |
| attn: softmax exp | 1.3% | 1.2 | 2.7% | 0.8 |
| the trace itself | 1.5% | 1.5 | 1.7% | 0.5 |
| everything else (each under 1%) | 2.9% | 2.8 | 3.9% | 1.1 |
| **the token** | | **98.2** | | **27.6** |

Cross-checks from the plain and split cells: the counter puts attention at 29% (1.5B) and 38% (0.5B) of the token, and the
DECODE SPLIT's attention core at 26.9 of 95.2 ms (1.5B) and 10.3 of 26.9 ms (0.5B). All eight threads run 66% (1.5B) and
48% (0.5B) of the decode wall; one runs alone 8% and 15%.

### Decode at 128 (KS5(c))

| operation | 1.5B share | 1.5B ms/token | 0.5B share | 0.5B ms/token | 7B share | 7B ms/token |
|---|---:|---:|---:|---:|---:|---:|
| matmul: int4 weights | 70.3% | 35.8 | 77.7% (head included) | 14.4 | 83.6% | 165.0 |
| matmul: int8 LM head | 18.3% | 9.3 | | | 11.1% | 22.0 |
| fan-out start and stop | 6.6% | 3.4 | 17.5% | 3.2 | 2.0% | 3.9 |
| attn: P.V product | 1.9% | 0.9 | 4.3% | 0.8 | under 1% | |
| attn: rest | under 1% | | 4.3% | 0.8 | under 1% | |
| everything else (each under 1%) | 4.6% | 2.3 | 7.0% | 1.3 | 3.1% | 6.1 |
| **the token** | | **50.9** | | **18.5** | | **197.4** |

The trace cannot split the int4 matmuls by projection (the workers' stacks start at the fan-out), so the projections come
from the counter (plain cells, generation 0) and the DECODE SPLIT:

| model | q/k/v | o | q/k/v + o | share of the token | q/k/v, o GB/s | MLP, head GB/s |
|---|---:|---:|---:|---:|---:|---:|
| 1.5B | 3.29 ms | 3.03 ms | **6.32 ms** | **12.5%** | 14.6, 12.1 | 20.1, 25.3 |
| 0.5B | 1.58 ms | 1.51 ms | 3.09 ms | 17.1% | 8.9, 7.2 | 18.2, 23.7 |
| 7B | 12.69 ms | 10.09 ms | 22.78 ms | 12.5% | 20.5, 19.8 | 23.6, 25.7 |

### First token at 128

| operation | 1.5B share | 1.5B ms | 0.5B share | 0.5B ms | 7B share | 7B ms |
|---|---:|---:|---:|---:|---:|---:|
| matmul: int4 weights (the prompt tile) | **89.6%** | 1,512 | **83.9%** | 433 | **95.6%** | 8,047 |
| attn: K.Q product | 3.0% | 50 | 4.8% | 25 | 1.3% | 106 |
| attn: P.V product | 1.2% | 21 | 1.5% | 8 | under 1% | |
| activation (SwiGLU) | 1.2% | 20 | 1.5% | 8 | under 1% | |
| matmul: quantize the activations | under 1% | | 2.2% | 11 | under 1% | |
| fan-out start and stop | under 1% | | 2.1% | 11 | under 1% | |
| everything else (each under 1%) | 4.8% | 81 | 2.4% | 13 | 3.3% | 279 |
| **the first token** | | **1,688** | | **516** | | **8,414** |

Inside the int4 row, `dotW4A8Tile4RowW16AVX2` is 92% (1.5B) and 86% (7B), and `unpackW4A8RowI16AVX2` 5% and 12%. All eight
threads run 85% (1.5B), 72% (0.5B) and 92% (7B) of the wall.

## Thermal limit

In each 1.5B 128-token cell the fourth generation, about 15 s into the load, ran with the package at 100 °C and its throttle
counter rising. Its first token took 1.7 to 2.5 s instead of 1.66 s, and decode 71 to 88 ms a token instead of 50.6. The
7B reached the limit after its first generation: 11 to 21 s to the first token and 270 to 560 ms a token in generations 1–3,
with one cell's median clock reading 0.4 GHz. Those generations are not graded (their plain passes differ by 24 to 68%), but
their breakdown is the same within two points: the int4 matmuls are 89% and 71% of the 1.5B's first token and decode, and
95% and 85% of the 7B's (`summary.txt`). The 7B's 3,900-token cells were not run: each would be a six-minute prefill in that
state, and the 2026-12-11 comparison has no 7B row at 3,900.

## What this says about each row

**KS2 D (key-tiled K, decode at 3,900): the estimate does not hold on this box.** Its estimate is the 2026-12-01 decode A/B
on the Ryzen, 1.153× (0.5B) and 1.159× (1.5B), measured before KS5(a), G and KS18 and on f32 KV. A 1.159× decode needs 13.7%
of the token removed. Here the whole K.Q product, the only part key-tiling changes, is 9.7% of the 1.5B's token at 3,900
and 7.4% of the 0.5B's. Even if it took no time the ceiling would be 1.107× and 1.080×, and tiling removes only part of it.
Attention is still large (28% and 34%), but its larger half is now the P.V product that reads V (10.8% and 17.4%), plus
the work-stealing loop and softmax row (6 to 10%). The Ryzen has four times the cores and a larger cache, so the split there
can differ: D's decode A/B on current `main`, already owed in the row, is what settles it. This profile says to expect much
less than 1.15×.

**KS5(c) (the small projections, decode at 128): the mechanism holds; read the bound as an upper end.** The row's bound was
"up to 1.8 / 2.2 ms (15.6% / 8.3% of the token at 128)" for the 0.5B and the 1.5B on the Ryzen. Here the projections are
6.32 ms of 50.6 (12.5%) on the 1.5B and 3.09 ms of 18.3 (17.1%) on the 0.5B: at least the share the row assumed. They still
stream at about half the rate of the MLP and the LM head in the same token (1.5B: 12–15 against 20–25 GB/s; 0.5B: 7–9
against 18–24), which is the row's premise. The ms figures cannot be checked on this box. If the projections streamed at
this box's own LM-head rate, they would save about 2.9 ms (5.7%) on the 1.5B and 2.0 ms (11%) on the 0.5B. That is about
two-thirds of the row's shares, so the row's "up to" is its upper end, not its expected gain. On the 7B the projections
already stream at about 20 GB/s, close to the MLP, and KS5(c) has little to take there (about 2.5% at the head's rate).

**First token at 128: the int4 prompt tile is the whole of it.** 84 to 96% of the wall is the int4 matmul tile, with all
threads busy; attention is 3 to 6% and nothing else reaches 3%. Closing the 0.61–0.62× gap of 2026-12-11 on this slice
means a faster prompt tile (KS3's lane: `dotW4A8Tile4RowW16AVX2` and its unpack), not attention, scheduling or the
activation quantizer.

**Also seen, not followed up:** decode's int4 matmuls ran `dotW4A8FoldF16RowAVX2`, the canonical layout the banners print,
not KS17's `Row4` interleaved kernels. This record does not check whether `Row4` is meant to apply to a sidecar load on
amd64. Decode spends 2 to 18% of its wall in fan-out start and stop at 128 (the 7B least, the 0.5B most), and 8 to 17% at
3,900, with one thread running alone 6 to 23% of the time.

## Superseded cells

The first pass loaded the test's library defaults (f32 KV, a direct load, the int8 head on the 0.5B), not the served ones.
Its cells are listed in `superseded-f32kv/` (summary and log only) and are not used above. On it the 1.5B decoded at 3,900
in 107 ms a token against 98 with f16 KV, and the 7B was refused by the load's fit guard, which priced f32 KV at the model's
full 131,072-token context; the guard was not bypassed. Its 1.5B 128-token cells were also re-run once under the 60 °C start
rule, added after the first set started at uneven temperatures.

## Files

- `scripts/`: `run.py` (one cell), `window.sh` (the cell order), `analyse.py` and `analyse_all.sh` (the trace attribution),
  `leaves.py` (the kernels each rule caught), `summary.py` (the tables), `served-options.patch` (the local test change).
  They are the copies that ran, with the paths of the working directory they ran in.
- `cells/`: per cell, the stamped output (`.out.txt`; `run.py` writes `.out`, renamed because the repository ignores `*.out`), the windows, ticks (busy CPUs, clock, package temperature, throttle count)
  and void terms (`.json`), and for traced cells the execution trace (`.trace.gz`), the CPU profile (`.cpu`) and the
  attribution (`.ops.json`, by phase and generations).
- `analysis.txt`, `summary.txt`, `leaves.txt`, `window.log`, `banners/`, `machine.txt`.
