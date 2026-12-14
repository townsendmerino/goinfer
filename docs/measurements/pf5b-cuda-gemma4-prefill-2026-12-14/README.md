# PF5b: Gemma-4 MoE CUDA prefill (batched dense/router/join + grouped experts + async DMA)

- **Date:** 2026-12-14
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8 GB, sm_75), Linux x86_64, NVIDIA driver `620.70.06`
- **Model & storage:** Gemma-4-26B-A4B int4 `.giw` bundle on local NVMe (`-backend cuda -ctx 8192 -moe-cache-experts`, 33 expert cache slots/layer)
- **Base commit:** `d28ca43ff`
- **Code:** `backend/cuda/moe_expert_major_gemma4.go:cudaResident.prefillGemma4ExpertMajorRun`, `backend/cuda/moe_rows.cu` (`rmsnorm_nw_rows`, `gemv_f32_f32_rows`)

## Summary

Ported the PF5b expert-major MoE prefill optimizations and full chunk batching to Gemma-4's parallel dense||MoE FFN:

1. **Batched dense branch** (`gemma4DenseRows`): `rmsnorm_quant_batched`, exact `bGemvRows` (`gemv_w4a8_rn`), `glu_quant_batched`, exact `bGemvRows`, `rmsnorm_f32_batched`, reusing `prefillPass`'s idle FFN and sandwich scratch (`p.mqB`, `p.mScB`, `p.gOb`, `p.uOb`, `p.dqB`, `p.dScB`, `p.sbB`).
2. **Batched pure-f32 router & MoE input norm** (`gemma4MoeRouteRows`): `rmsnorm_nw_rows`, `gemv_f32_f32_rows`, `moe_route_rows`, flat `scale_wgt_by_expert` over `M*topK`, and `rmsnorm_quant_batched` for `g4preFFN2`. Temporary `g4rnAll` and `logits` are released after stream sync, before allocating `st.scratch`.
3. **Cache-aware admission, async DMA overlap, and grouped expert compute**: `r.drainCPUCopies()`, `moecache.AdmissionOrder`, `prefillDMABegin`/`prefillDMAExpert` with per-slot `pfUse` event tracking, and `moeExpertsGrouped` (`gemv_w4a8_moe_rows` + `glu_quant_rows`, GELU-tanh).
4. **Batched Phase 4 join**: `rmsnorm_f32_batched`, `residual_batched`, `rmsnorm_f32_batched`, `residual_batched`, and flat `scale_vec` over `M*hidden`.

## Correctness & Bit-Identity

All device tests ran on the RTX 2070 SUPER (8 GB, driver `620.70.06`):

- `TestKernelFMALint` + `TestKernelFMALint_coversEmbeddedPTX`: **PASS** (44 contracted kernels, all float MACs explicit).
- `TestKernelLocalMemoryCensus`: **PASS** (599 entry points across 73 modules; `rmsnorm_nw_rows` and `gemv_f32_f32_rows` declare 0 B/thread local memory).
- `TestPipelineLint_boundKernelsAreLaunched`: **PASS** (137 Pipeline fields, 0 bound-and-dead, 0 launched-but-unbound).
- `TestMoERows_gemma4RouterEqualsPerRow`: **PASS** (`111592` `rn` values, `5328` logits, `407` routed `(expert, weight)` pairs bit-identical at `{128, 2816, 8}` and `{16, 200, 3}` with non-zero router bias).
- `TestMoERows_kernelsEqualPerPair`, `TestMoERows_residualIdenticalToPerPair`, `TestMoERows_routerEqualsPerRow`: **PASS**.
- `TestPrefillMoE_real26B`: **PASS** (`0/262144` logits differ, `max |diff| = 0`, batched prefill vs sequential W4A8 decode on Gemma-4-26B-A4B int4).

## 10-Pair Interleaved A/B/B/A Gate (`TestPrefillDecomp -decomp.pairs g4pf5b`)

Same-process 10-pair interleaved (`off on on off`) cold prefill on Gemma-4-26B-A4B int4 (`-decomp.ctx 8192`, `GOINFER_DECOMP_MOECACHE=1`, 33 cache slots/layer, `VmSwap=0.0 MiB`, 1-min load 1.38–2.32):

| Depth | Off (median) | On (median) | Median speedup (off/on) | Min / Max ratio | Pairs faster | Bit-identical logits | Peak live scratch (off / on) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K=512 | 3.932 s | 0.992 s | **3.975×** | 3.832× / 3.994× | **10 / 10** | `dec8011a7b6e640d` (all 20 cells) | 139.48 MiB / 139.48 MiB |
| K=2048 | 17.800 s | 6.241 s | **2.853×** | 2.844× / 2.857× | **10 / 10** | `e79ef1fb36a3b0f7` (all 20 cells) | 187.48 MiB / 187.48 MiB |

## Cold Decomposition Breakdown (After)

Single-run profiled breakdown (`TestPrefillDecomp`, `GOINFER_DECOMP_RUNS=1`, `-decomp.ctx 8192`):

| Depth | Unprofiled wall | Throughput | `gemv` | `attn` | `glue` | `moeFFN` | MoE parts (`route` / `admit` / `expert` / `fold`) | Launches | Peak live scratch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K=512 | 1.008 s | 508.0 tok/s | 63.8 ms | 138.0 ms | 23.1 ms | 1.044 s (82.3%) | 168.2 ms / 360.0 ms / 458.0 ms / 24.6 ms | 7,975 | 139.48 MiB |
| K=2048 | 6.303 s | 324.9 tok/s | 255.1 ms | 2.844 s | 92.6 ms | 4.056 s (56.0%) | 673.1 ms / 1.329 s / 1.820 s / 98.6 ms | 29,347 | 187.48 MiB |

## Gate Verdict

Passes all four conditions of the bit-identical speed rule (`CLAUDE.md`, "Measurement discipline"):
- Bit-identical outputs (`0/262144` logits differ on `TestPrefillMoE_real26B`, identical FNV-64a hash across all 20 timed cells at K=512 and K=2048).
- Peak live device scratch not higher (`139.48 MiB` vs `139.48 MiB` at K=512; `187.48 MiB` vs `187.48 MiB` at K=2048).
- Faster on 10 of 10 timed pairs at both K=512 (3.975×) and K=2048 (2.853×).
- Replaces the Gemma-4 expert-major prefill path (the `g4BatchOff` field is a test-only A/B seam).
