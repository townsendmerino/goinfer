# WebGPU against goinfer's own CUDA and Metal, re-measured (2026-12-23)

<!-- citations-at: 0ee39f022 -->

**Read against [`registration.md`](registration.md)**, written before any timed run and amended once (10:14 PST), before the one step it
covers was repeated. **All 9 cells on the RTX 2070 SUPER and all 6 on the M1 Pro are valid:** 4 complete pairs each, both arms on their
resident decode path, no void start, no void cell. Method, prompts, harness and grader are November's
([`../webgpu-baseline-2026-11/`](../webgpu-baseline-2026-11/README.md)); only the servers are newer.

**The first-token rows below, and the first-token line set beside November's, are superseded** by [the evening session](#first-token-again-on-newer-servers-2026-12-23-evening) below.
The decode rows stand.

Share = WebGPU's fraction of the native backend's speed, per A B B A pair (decode: WebGPU ÷ native tok/s; first token: native ÷ WebGPU
ms). Median of 4 pairs, min–max beside it.

## RTX 2070 SUPER, 8 GB: WebGPU over Vulkan against CUDA

| cell | CUDA | WebGPU | WebGPU's share of CUDA's speed | predicted |
|---|---|---|---|---|
| decode 0.5B @128 | 539.8 tok/s | 380.4 tok/s | **0.704** (0.703–0.706) | 0.50–0.70 above |
| decode 1.5B @128 | 266.4 tok/s | 206.2 tok/s | **0.774** (0.774–0.775) | 0.55–0.75 above |
| decode 7B @128 | 83.1 tok/s | 77.8 tok/s | **0.937** (0.936–0.939) | 0.70–0.90 above |
| decode 0.5B @2048 | 461.5 tok/s | 324.3 tok/s | **0.703** (0.701–0.705) | 0.35–0.60 above |
| decode 1.5B @2048 | 241.1 tok/s | 174.6 tok/s | **0.724** (0.720–0.724) | 0.45–0.75 held |
| decode 7B @2048 | 76.8 tok/s | 67.3 tok/s | **0.877** (0.875–0.880) | 0.60–0.85 above |
| TTFT 0.5B, 1,052-token prompt | 43.1 ms | 220.1 ms | **0.197** (0.194–0.198) | 0.15–0.35 held |
| TTFT 1.5B, 1,052-token prompt | 102.9 ms | 535.0 ms | **0.192** (0.192–0.194) | 0.20–0.38 below |
| TTFT 7B, 1,052-token prompt | 460.9 ms | 1,917.8 ms | **0.240** (0.240–0.241) | 0.25–0.50 below |

**Provenance:** goinfer `0ee39f022`, aikit v2.4.0 (sha256 `a1400713…` serve-cuda, `0f96e8c7…` serve-webgpu); harness goinfer `018cbe74c` from
a clean tree, so `goinfer_commit` in the harness JSON names the harness, not the servers · driver 620.70.06 · Ryzen 9 5900XT, Linux
7.3.4-202.nobara.fc44 · qwen2.5-coder 0.5B / 1.5B and qwen2.5-7b-instruct, Q4_K_M GGUF from `~/models` on NVMe, `-quant int4` on both arms, ctx
4096, greedy, seed 1 · 09:16:54–09:37:43 PST under one exclusive timing lock · the desktop compositor held 117 MiB of the card · decode
cells started at load 0.50–0.98 · swap in use fell by 11 MiB. Raw: [`results-cuda/`](results-cuda/).

## M1 Pro (14-core GPU), 16 GB: WebGPU over Metal against Metal

| cell | Metal | WebGPU | WebGPU's share of Metal's speed | predicted |
|---|---|---|---|---|
| decode 0.5B @128 | 281.8 tok/s | 68.1 tok/s | **0.243** (0.204–0.289) | 0.28–0.40 below |
| decode 1.5B @128 | 129.9 tok/s | 36.7 tok/s | **0.283** (0.282–0.283) | 0.35–0.48 below |
| decode 0.5B @2048 | 193.9 tok/s | 54.8 tok/s | **0.283** (0.277–0.287) | 0.25–0.45 held |
| decode 1.5B @2048 | 109.2 tok/s | 34.4 tok/s | **0.315** (0.311–0.324) | 0.30–0.48 held |
| TTFT 0.5B, 1,052-token prompt | 255.5 ms | 1,299.6 ms | **0.197** (0.191–0.204) | 0.12–0.28 held |
| TTFT 1.5B, 1,052-token prompt | 875.5 ms | 3,911.9 ms | **0.224** (0.223–0.226) | 0.15–0.30 held |

**Provenance:** goinfer `0ee39f022`, aikit v2.4.0 (sha256 `ddc4fdf0…` serve-metal, `7e774210…` serve-webgpu); the same harness · macOS 26.7.3 ·
qwen2.5-coder 0.5B / 1.5B Q4_K_M GGUF from `~/models` on the internal SSD, `-quant int4` on both arms, ctx 4096, greedy, seed 1 ·
09:18:28–10:12:12 PST, and 10:24:09–10:35:49 PST for the repeated step, each under the exclusive timing lock, desktop apps open · no thermal
or performance warning recorded · on battery from 09:31:30 to 09:49:30 (all of decode 0.5B and of 1.5B @128), on AC after that.
The 7B was not run here. Raw: [`results-metal/`](results-metal/).

**What to know about these cells:**
- **0.5B @128 is uneven.** Its pairs read 0.289, 0.281, 0.204 and 0.204: WebGPU went from about 81 to about 58 tok/s halfway through while Metal
  stayed level. Load rose from 1.6 to 2.5, inside the void rule, so the cell stands and no pair was added (fixed N). The cause is not known.
- **1.5B @2048 is the repeat.** The first attempt stopped after 3 of 4 pairs (the amendment); it read 0.326, 0.325 and 0.312 and is not
  pooled. About the time the repeat began, two short compile jobs of a few seconds each ran without the timing lock. The one cell they can
  have touched, the first Metal one, read 108.8 tok/s against 107.3–110.3 for the rest.
- **63 of 64 tokens:** WebGPU's completions in that cell end one token early, every time, so its rates are over 63 tokens.

## Beside November's reading

Two dated readings, not a ratio of them (`../noise-registry.md`, TE3): both arms are newer builds, and the RTX machine also has a new
processor, driver and kernel.

| WebGPU's share | November, of CUDA (0.5B / 1.5B / 7B) | now | November, of Metal (0.5B / 1.5B) | now |
|---|---|---|---|---|
| decode @128 | 45 / 51 / 75% | 70 / 77 / 94% | 29 / 37% | 24 / 28% |
| decode @2048 | 13 / 17 / 39% | 70 / 72 / 88% | 16 / 20% | 28 / 31% |
| first token, 1,052 tokens | 10 / 12 / 18% | 20 / 19 / 24% | 11 / 13% | 20 / 22% |

- **Long contexts no longer cost WebGPU much more than they cost the native backend.** From depth 128 to 2048 WebGPU loses 15 / 15 / 13% of its
  rate on the RTX card, and CUDA 15 / 9 / 8%.
- **On the M1 Pro the short-context share fell while WebGPU's 1.5B rate did not** (36.8 tok/s in November, 36.7 now): Metal's own rate
  is higher in this reading (99.2 then, 129.9 now).
- **The first token was the widest gap to CUDA that morning**, four to five times slower at every size.

**Against the predictions:** 6 of 15 held. Five decode cells on the RTX card came in above their band. The 1.5B and 7B first token there, and
both depth-128 cells on the M1 Pro, came in below.

## First token again, on newer servers (2026-12-23, evening)

Three changes to WebGPU's int4 prefill merged after the tables above (goinfer #2092, #2094 and #2095), so the five first-token cells were
repeated with both arms rebuilt. The registration's second amendment sets this out, written before any reading. **All 5 cells are valid:** 4
complete pairs each, no void cell.

| cell, 1,052-token prompt | native | WebGPU | WebGPU's share | predicted |
|---|---|---|---|---|
| 0.5B, RTX 2070 SUPER, against CUDA | 43.5 ms | 118.8 ms | **0.366** (0.362–0.371) | 0.30–0.42 held |
| 1.5B, the same | 103.0 ms | 319.2 ms | **0.322** (0.321–0.323) | 0.26–0.36 held |
| 7B, the same | 462.0 ms | 1,317.6 ms | **0.351** (0.350–0.351) | 0.28–0.38 held |
| 0.5B, M1 Pro, against Metal | 244.2 ms | 699.2 ms | **0.351** (0.348–0.353) | 0.27–0.40 held |
| 1.5B, the same | 823.9 ms | 2,185.4 ms | **0.378** (0.375–0.378) | 0.32–0.45 held |

**Provenance:** goinfer `7fa33e467`, aikit v2.4.0 (sha256 `5068a77e…` serve-cuda and `8b424959…` serve-webgpu on the RTX machine, `e6543bc2…`
serve-metal and `079e1ce3…` serve-webgpu on the M1 Pro) · harness, models, prompts and flags as above · RTX machine 17:52:34–17:57:30 PST,
driver 620.70.06, cells started at load 0.59–0.97, compositor holding 117 MiB · M1 Pro 17:55:02–18:02:57 PST, on AC, cells started at load
0.87–1.99, no thermal or performance warning recorded · each under the exclusive timing lock. Raw: [`results-cuda-prefill/`](results-cuda-prefill/),
[`results-metal-prefill/`](results-metal-prefill/).

No ratio is taken between this session and the morning's (`../noise-registry.md`, TE3). The speed of each change on its own is in its own
record: [the staged product](../webgpu-prefill-staging-2026-12/README.md), [block attention](../webgpu-prefill-attention-block-2026-12/README.md)
and [index-order sums](../webgpu-prefill-inorder-2026-12/README.md).

## Longest context each server plans (untimed, from its banner, `-quant int4`)

| model | CUDA, default plan | WebGPU on that card, default plan | Metal, default plan | WebGPU on the M1 Pro, default plan |
|---|---|---|---|---|
| 0.5B | 65,536-position pool for 4 conversations | 4 × 16,384 | 32,768-position pool for 2 | 4 × 16,384 |
| 1.5B | 65,536-position pool for 4 | 4 × 16,384 | 32,768-position pool for 2 | 4 × 16,384 |
| 7B | 50,944-position pool for 4 | 1 × 16,384 (4 asked) | not run | not run |

One conversation can use 32,768 positions, the models' window, on CUDA and Metal, and 16,384 on WebGPU with its default f32 cache.
`--kv f16` and `--kv i8` raise WebGPU's cap to 32,768 and 65,536 (`internal/runtime/memprice/webgpu.go:WebGPUCtxCeilingFor`); no server was
started with them here.
