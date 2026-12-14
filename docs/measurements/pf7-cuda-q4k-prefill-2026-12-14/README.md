# PF7 — CUDA Q4_K/Q5_K/Q6_K Tensor-Core MMA GEMM and `hd=96` Fused Attention

- **Date:** 2026-12-14
- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8192 MiB, compute 7.5, 40 SMs), driver `620.70.06`
- **Toolchain:** Go `go1.27`, NVRTC `12.9` (`compute_75`)
- **Base commit:** `16c2aaee8`
- **Checkpoint:** `/home/francis/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf` (`q4k`, `hd=96`, 32 layers: 81 `Q4_K` tensors, 32 `Q5_K` `attn_qkv` tensors, 17 `Q6_K` `ffn_down`/`output` tensors; local SSD)
- **Thermal / load note:** Run exclusively under `repotool timing-lock run` on an idle GPU, matched A B B A interleaving in one process.

## 1. Mechanism

1. **`attn_fused_hd96`** (`backend/cuda/attn_fused.cu`): instantiates `attn_fused_impl<96>` (`BM=64`, `BN=64`, `HD=96`, `OT=12`, `KPAD=8`, 27,136 B dynamic shared memory, 0 B local memory), wired into `attnFusedFor`, `fusedLoadedFor`, `fusedMayServe`, and `bindFastPrefill`.
2. **`gemm_g32_mma`** (`backend/cuda/gemm_g32_mma.cu`): `sm_75` `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` tensor-core GEMMs (`gemm_q4k_g32_mma`, `gemm_q5k_g32_mma`, `gemm_q6k_g32_mma`) for per-32 activation quantization (`actG32`).
   - `Q4_K` codes (`[0..15]`), `Q5_K` codes (`[0..31]`), and `Q6_K` codes (`[-32..31]`) all fit signed `s8` directly.
   - Each 32-element (`Q4_K`/`Q5_K`, two `m8n8k16` MMAs) or 16-element (`Q6_K`, one `m8n8k16` MMA) sub-block dot product is exact in `int32`; only cross-super-block `f32` accumulation is re-associated relative to `prefill_g32.cu`.
   - Stages one 256-element super-block of activations (`Ash[64][68]`) plus per-32 scales and sums (`aSsh[64][9]`, `aUsh[64][9]`) in 22,016 B of bank-conflict-free shared memory; 0 B per-thread local memory.
3. **Selection (`choosePassKernels`, `FastPrefillFloor`, `useGemmG32MMA`):** enabled for `actG32` under `GOINFER_CUDA_FAST_PREFILL` above `fastPrefillFloor` (512 tokens), with `GOINFER_CUDA_FAST_PREFILL=0` or `Options.ExactPrefill` keeping the bit-exact `prefill_g32.cu` and `attn_batched` path.

## 2. Kernel Accuracy & Census

- `TestKernelFMALint` & `TestKernelFMALint_coversEmbeddedPTX`: PASS (45 linted kernels, 0 bare float MACs).
- `TestPipelineLint_boundKernelsAreLaunched`: PASS (139 Pipeline fields, 0 bound-and-dead, 0 launched-but-unbound).
- `TestKernelLocalMemoryCensus`: PASS (0 B local memory in `gemm_g32_mma.ptx` and `attn_fused_hd96`).
- `TestGemmG32MMA_vsExact` (synthetic `Q4_K`, `Q5_K`, `Q6_K`, aligned and non-aligned `M`/`N`, bias, `accum=0/1`):
  - `q4k`: `rel = 1.50e-7 .. 2.64e-7`, `cos = 1.00000000`
  - `q5k`: `rel = 1.02e-7 .. 2.48e-7`, `cos = 1.00000000`
  - `q6k`: `rel = 1.48e-7 .. 3.40e-7`, `cos = 1.00000000`
- `TestAttnFused_vsExact` (including `hd=96` across `M ∈ {1, 7, 64, 65, 512}`, `startPos ∈ {0, 5, 1024}`, and all 5 seams `mha`/`gqa`/`window`/`sinks`/`window+sinks+gqa`): PASS.

## 3. End-to-End Fidelity Gate (`Phi-3-mini-4k-instruct-q4.gguf`, `q4k`)

Measured by `TestPF7_Phi3FastPrefillFidelityAndSpeed` on frozen prose prompts from `decoder.PrefillGatePromptSet` (greedy decoding, 32-token free-running continuation after prefill, `fastAttn + fastGemm` vs exact):

| Depth (`K`) | Prompts | Min logits cosine | Worst `maxAbs` | Argmax match | 32-tok greedy decode agreement | Fast launches (`attn` / `gemm`) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 5 | `0.99975439` | `4.50e-01` | **5 / 5 (100%)** | 101 / 160 (2/5 prompts 32/32 exact) | 32 / 224 |
| 3900 | 2 | `0.99986156` | `4.13e-01` | **2 / 2 (100%)** | 59 / 64 (1/2 prompts 32/32 exact) | 64 / 448 |

## 4. Matched A B B A Speed & Decomposition (`Phi-3-mini-4k-instruct-q4.gguf`, `q4k`)

### Matched A B B A (`TestPF7_Phi3FastPrefillFidelityAndSpeed`)

| Depth (`N`) | Pairs | Exact median | Fast median | Median speedup | Pairs faster | Fast throughput | Peak scratch (before → after) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 10 | `1,341.4 ms` | `196.8 ms` | **6.82×** | **10 / 10** | `2,601.5 tok/s` | `72.62 MiB → 72.62 MiB` |
| 3900 | 2 | `37,325.7 ms` | `2,186.7 ms` | **17.07×** | **2 / 2** | `1,783.5 tok/s` | `290.50 MiB → 290.50 MiB` |

### Profiled Category Breakdown (`TestPrefillDecomp`, `GOINFER_DECOMP_QUANT=q4k`)

| Depth (`N`) | Category | Exact (`FAST_PREFILL=0`) | Fast (`FAST_PREFILL=1`) | Category speedup |
|---:|---|---:|---:|---:|
| 512 | `gemv` | `1,083 ms` | `156.4 ms` | **6.92×** |
| 512 | `attn` | `227 ms` | `21.6 ms` | **10.5×** |
| 512 | `glue` | `18 ms` | `17.1 ms` | 1.05× |
| 3900 | `gemv` | `8,316 ms` | `1,160.7 ms` | **7.16×** |
| 3900 | `attn` | `28,888 ms` | `896.7 ms` | **32.2×** |
| 3900 | `glue` | `113 ms` | `111.0 ms` | 1.02× |

Device and host memory: 0 B additional prefill scratch (`peakLive` unchanged at 72.62 MiB for `N=512` and 290.50 MiB for `N=3900`), no change to longest context that fits.
