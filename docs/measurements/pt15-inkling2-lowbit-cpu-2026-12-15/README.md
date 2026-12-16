<!-- citations-at: 82955246a -->
# PT15: AVX2 and NEON CPU kernels for Inkling 2's native low-bit experts (2026-12-15)

Evidence for the SIMD kernels replacing `aikit/linalg`'s scalar path for all seven native GGUF low-bit formats (`IQ2_S`, `IQ2_XXS`, `NVFP4`, `IQ2_XS`, `IQ1_S`, `Q2_0`, `MXFP4`) and `dotLanes8` on `amd64` (AVX2 + F16C) and `arm64` (NEON).

## Summary

- **Step 0 (CPU decode profile):** on an AMD Ryzen 9 5900XT running `Inkling-2-Mini-UD-Q2_K_XL.gguf` with `--native-experts` on (`Backend: "cpu"`, `Quant: "int4"`, `KVQuant: "auto"`, `GOMAXPROCS=32`), `linalg.matmulGGML` accounts for **96.10%** of CPU decode samples (`dequantGGMLRow` 73.00% + `dotLanes8` 22.82% + loop 0.28%).
- **Kernel-only A B B A (10 pairs/cell, real Inkling 2 expert matrices, all 7 kinds):**
  - **AMD Ryzen 9 5900XT (AVX2 + F16C):** all **28/28 cells 10/10 pairs faster**, bit-identical. At `M = 1` (decode): **6.31–10.84×** at 1 worker, **3.65–22.02×** at 32 workers. At `M = 32` (prompt): **3.27–3.86×** at 1 worker, **2.74–3.04×** at 32 workers.
  - **Apple M1 Pro (NEON):** all **28/28 cells 10/10 pairs faster**, bit-identical. At `M = 1` (decode): **3.64–6.79×** at 1 worker, **2.37–4.09×** at 8 workers. At `M = 32` (prompt): **1.69–1.89×** at 1 worker, **1.72–1.99×** at 8 workers.
- **Whole-token in-process A B B A on `Inkling-2-Mini-UD-Q2_K_XL.gguf` (Ryzen 9 5900XT, 10 pairs, 8 greedy decode tokens/arm):**
  - Scalar median **1,632.24 ms/tok (0.613 tok/s)** → AVX2 median **516.16 ms/tok (1.937 tok/s)**: **3.174× speedup, 10/10 pairs faster** (range `2.676×–3.739×`).
  - Full-logits SHA-256 across all 40 runs (20 scalar + 20 AVX2): identical `3eb66af0be5ebed1`.
  - Peak resident memory (`VmHWM`): scalar median **4,289.6 MiB** vs AVX2 **4,288.3 MiB** (0 swap on every run).
- **Apple M1 Pro (16 GB) whole-model note:** `Inkling-2-Mini-UD-Q2_K_XL.gguf` is not stored on the 16 GB Apple M1 Pro's local disk (and a full load with KV/scratch is tight for 16 GB); NEON measurements are kernel-only on the same seven extracted real expert matrices.

## Shipping rule check (all four conditions hold)

1. **Bit-identical outputs:** verified via `TestGGMLNative_rowMatchesGolden`, `TestGGMLNative_dotLanes8BitIdentical`, `TestGGMLNative_simdBitIdenticalRandom` (odd/even block counts, odd/even `N`, `M = 1` and `M > 1`, serial and parallel, `outScale != 1`), `TestGGMLNative_simdCatchesPlants`, `TestOverRead_everyKernel` (OS guard pages on both ends of every input on both arches), all 7 real Inkling 2 expert matrices on both arches, and whole-model 8-token full-logits SHA-256 (`3eb66af0be5ebed1`) on Inkling 2.
2. **Scratch and allocated memory not higher:** `TestGGMLNative_zeroAllocs` verifies `0` allocs/run on `M = 1` serial and `dotLanes8`; fused `M = 1` kernels eliminate the per-row f32 dequantization scratch buffer; whole-model `VmHWM` is flat (`4,289.6 → 4,288.3 MiB`, 0 swap).
3. **Faster on at least 9 of 10 timed pairs:** **10/10** on all 28/28 kernel cells on Ryzen 9 5900XT, **10/10** on all 28/28 kernel cells on Apple M1 Pro, and **10/10** on whole-token Inkling 2 decode on Ryzen 9 5900XT.
4. **Replaces code rather than adding a second path:** replaces the scalar `M = 1` and `dotLanes8` execution on `amd64` (AVX2/F16C) and `arm64` (NEON); the scalar path remains only as the fallback for unsupported ISAs / `aikit_noavx2` and as the test reference.

## Provenance

- **x86_64 host:** AMD Ryzen 9 5900XT (Zen 3, 16 cores / 32 threads), 62.7 GiB DDR4 at 2,133 MT/s, Linux 7.3.4, Go 1.27.5.
- **arm64 host:** Apple M1 Pro (8 cores), 16 GB RAM, macOS, Go 1.27.
- **Checkpoint:** `Inkling-2-Mini-UD-Q2_K_XL.gguf` (9,138,716,608 bytes; local NVMe on the Ryzen 9 5900XT host).
- **goinfer base:** `82955246a`.
- **aikit base:** `36aa1cc` (`v2.2.3`) vs branch `pt15-ggml-native-simd`.
- **Timing discipline:** every timed run held the host's exclusive timing lock (`repotool timing-lock run`). The Ryzen 9 5900XT kernel ABBA started at 1-min load `1.20` (`MemAvailable` 58.2 GiB); the Apple M1 Pro clean kernel ABBA started at 1-min load `3.40` (< 4.0); the Ryzen 9 5900XT whole-token A/B started at 1-min load `0.39` (`MemAvailable` 58.1 GiB; per-pair load averages reflect the 32-worker benchmark itself). One earlier M1 Pro run started at load `4.54` (> 4.0) and was discarded as void and re-run cleanly.

## Step 0: Tensor Census & CPU Decode Profile

### Tensor-type census of `Inkling-2-Mini-UD-Q2_K_XL.gguf`

24 physical layers (`blk.0`–`blk.23`), layers `6..17` looped 3× (48 visits/token), 128 experts, 8 active experts/visit, `hidden=2304`, `inter=1152`. All 48 expert tensors (7.35 GiB, 86.4% of file) are native low-bit kinds (`Inkling-2-Mini-Q8_0.gguf` has 0 native low-bit expert bytes):

| Kind | Role & shape | Static tensors | Static file bytes | Static share | Visit-weighted matmuls / active expert / tok | Visit-weighted bytes / active expert / tok |
|---|---|---:|---:|---:|---:|---:|
| `IQ2_S` | `gate_up` `[2304, 2304, 128]` | 11 | 2,394,095,616 (2,283.2 MiB) | 30.3% | 42 | 35,707,392 (34.05 MiB) |
| `NVFP4` | `down` `[1152, 2304, 128]` | 11 | 2,102,132,736 (2,004.8 MiB) | 26.6% | 27 | 40,310,784 (38.44 MiB) |
| `Q2_0` | `down` `[1152, 2304, 128]` | 12 | 1,146,617,856 (1,093.5 MiB) | 14.5% | 20 | 14,929,920 (14.24 MiB) |
| `IQ2_XXS` | `gate_up` `[2304, 2304, 128]` | 5 | 875,888,640 (835.3 MiB) | 11.1% | 26 | 17,791,488 (16.97 MiB) |
| `IQ1_S` | `gate_up` `[2304, 2304, 128]` | 6 | 796,262,400 (759.4 MiB) | 10.1% | 16 | 8,294,400 (7.91 MiB) |
| `IQ2_XS` | `gate_up` `[2304, 2304, 128]` | 2 | 392,822,784 (374.6 MiB) | 5.0% | 12 | 9,206,784 (8.78 MiB) |
| `MXFP4` | `down` `[1152, 2304, 128]` | 1 | 180,486,144 (172.1 MiB) | 2.3% | 1 | 1,410,048 (1.34 MiB) |

### In-process CPU decode profile (16 greedy tokens, Ryzen 9 5900XT, `GOMAXPROCS=32`)

Total samples: `589.65 s` across 32 threads (`29.69 s` wall, ~1,856 ms/tok; profile context only).

| Function | Cum CPU | Share |
|---|---:|---:|
| `linalg.matmulGGML` (total) | 566.68 s | **96.10%** |
| ↳ `dequantIQ2SBlk` | 160.01 s | 27.14% |
| ↳ `dotLanes8` | 134.57 s | 22.82% |
| ↳ `dequantIQ2XXSBlk` | 91.87 s | 15.58% |
| ↳ `dequantNVFP4Blk` (`UE4M3ToF32Half` 3.61%) | 80.89 s | 13.72% |
| ↳ `dequantIQ2XSBlk` | 42.08 s | 7.14% |
| ↳ `dequantIQ1SBlk` | 31.09 s | 5.27% |
| ↳ `dequantQ2_0Blk` | 14.86 s | 2.52% |
| ↳ `dequantMXFP4Blk` | 2.51 s | 0.43% |
| ↳ `dequantGGMLRow` + `matmulGGML` loop overhead | 8.80 s | 1.49% |
| All other (W8A8 LM head 1.28%, W4A8 dense 0.73%, runtime ~1.9%) | 22.97 s | **3.90%** |

## Kernel-only A B B A: AMD Ryzen 9 5900XT (AVX2 + F16C)

One real expert matrix (expert 0 with its `.scale`) per kind extracted from `Inkling-2-Mini-UD-Q2_K_XL.gguf`:
- `iq2_s` (`blk.9.ffn_gate_up_exps.weight`, Gate `1152×2304`), `iq2_xxs` (`blk.5`), `iq2_xs` (`blk.8`), `iq1_s` (`blk.0`)
- `nvfp4` (`blk.5.ffn_down_exps.weight`, `2304×1152`), `q2_0` (`blk.0`), `mxfp4` (`blk.20`)

Ratio = scalar time ÷ SIMD time (> 1 means SIMD is faster). All 28 cells bit-identical, 0 void.

| Kind | N | K | M | w | Scalar (µs) | AVX2 (µs) | Median | Wins | Pairs 1–10 (A/B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `iq2_s` | 1152 | 2304 | 1 | 1 | 3145.4 | 370.8 | **8.479×** | 10/10 | `8.419 8.486 8.428 8.415 8.490 8.476 8.488 8.467 8.484 8.482` |
| `iq2_s` | 1152 | 2304 | 1 | 32 | 373.6 | 70.2 | **5.186×** | 10/10 | `15.473 5.278 5.067 5.093 4.657 5.043 5.087 13.121 27.507 47.241` |
| `iq2_s` | 1152 | 2304 | 32 | 1 | 29193.2 | 8761.7 | **3.341×** | 10/10 | `3.369 3.368 3.369 3.364 3.346 3.333 3.325 3.327 3.335 3.330` |
| `iq2_s` | 1152 | 2304 | 32 | 32 | 2243.5 | 799.7 | **2.812×** | 10/10 | `2.748 2.814 2.810 2.846 2.760 2.759 2.816 2.872 2.806 2.853` |
| `iq2_xxs` | 1152 | 2304 | 1 | 1 | 3429.5 | 334.3 | **10.269×** | 10/10 | `10.186 10.238 10.264 10.185 10.275 10.277 10.278 10.278 10.302 10.244` |
| `iq2_xxs` | 1152 | 2304 | 1 | 32 | 1291.3 | 61.2 | **22.020×** | 10/10 | `13.622 49.707 26.823 14.530 50.936 17.063 70.607 20.169 12.779 23.870` |
| `iq2_xxs` | 1152 | 2304 | 32 | 1 | 29522.1 | 9040.8 | **3.273×** | 10/10 | `3.284 3.279 3.277 3.279 3.279 3.263 3.269 3.262 3.263 3.265` |
| `iq2_xxs` | 1152 | 2304 | 32 | 32 | 2237.4 | 798.8 | **2.791×** | 10/10 | `2.771 2.800 2.825 2.790 2.679 2.738 2.791 2.823 2.555 2.866` |
| `nvfp4` | 2304 | 1152 | 1 | 1 | 2249.4 | 241.3 | **9.321×** | 10/10 | `9.289 9.238 9.300 9.318 9.322 9.321 9.338 9.325 9.320 9.322` |
| `nvfp4` | 2304 | 1152 | 1 | 32 | 253.5 | 58.9 | **4.378×** | 10/10 | `4.560 3.832 3.520 4.978 4.239 4.325 16.363 4.485 4.431 3.785` |
| `nvfp4` | 2304 | 1152 | 32 | 1 | 28408.1 | 7724.9 | **3.673×** | 10/10 | `3.666 3.669 3.665 3.664 3.666 3.684 3.683 3.685 3.678 3.680` |
| `nvfp4` | 2304 | 1152 | 32 | 32 | 2036.1 | 698.6 | **2.909×** | 10/10 | `3.031 2.864 2.896 3.001 2.938 2.839 2.794 2.899 2.920 3.000` |
| `iq2_xs` | 1152 | 2304 | 1 | 1 | 3276.3 | 374.0 | **8.761×** | 10/10 | `8.677 8.724 8.775 8.762 8.761 8.763 8.755 8.761 8.706 8.763` |
| `iq2_xs` | 1152 | 2304 | 1 | 32 | 347.2 | 68.9 | **5.196×** | 10/10 | `4.516 4.967 14.298 43.652 18.087 11.551 4.805 5.307 5.085 4.969` |
| `iq2_xs` | 1152 | 2304 | 32 | 1 | 29499.3 | 8934.9 | **3.304×** | 10/10 | `3.296 3.309 3.306 3.288 3.307 3.309 3.299 3.305 3.304 3.288` |
| `iq2_xs` | 1152 | 2304 | 32 | 32 | 2235.0 | 818.3 | **2.739×** | 10/10 | `2.726 2.769 2.745 2.570 2.736 2.697 2.774 2.709 2.781 2.742` |
| `iq1_s` | 1152 | 2304 | 1 | 1 | 2885.2 | 266.3 | **10.836×** | 10/10 | `10.838 10.843 10.854 10.819 10.837 10.840 10.832 10.834 10.827 10.829` |
| `iq1_s` | 1152 | 2304 | 1 | 32 | 325.8 | 59.8 | **5.539×** | 10/10 | `5.487 5.417 5.591 4.875 5.669 5.594 4.902 5.389 6.130 5.647` |
| `iq1_s` | 1152 | 2304 | 32 | 1 | 29238.6 | 8640.6 | **3.387×** | 10/10 | `3.399 3.407 3.399 3.397 3.387 3.381 3.377 3.383 3.379 3.387` |
| `iq1_s` | 1152 | 2304 | 32 | 32 | 2194.9 | 779.0 | **2.816×** | 10/10 | `2.823 2.895 2.840 2.850 2.762 2.733 2.809 2.927 2.789 2.803` |
| `q2_0` | 2304 | 1152 | 1 | 1 | 1703.4 | 270.4 | **6.314×** | 10/10 | `6.305 6.325 6.293 6.299 6.302 6.301 6.322 6.333 6.332 6.333` |
| `q2_0` | 2304 | 1152 | 1 | 32 | 231.1 | 64.8 | **3.653×** | 10/10 | `3.697 3.810 3.391 3.496 3.624 3.741 3.773 3.683 3.484 3.564` |
| `q2_0` | 2304 | 1152 | 32 | 1 | 28003.8 | 7235.0 | **3.862×** | 10/10 | `3.883 3.880 3.879 3.865 3.847 3.853 3.877 3.858 3.858 3.835` |
| `q2_0` | 2304 | 1152 | 32 | 32 | 2015.2 | 663.4 | **3.041×** | 10/10 | `3.045 3.041 3.081 3.046 2.983 3.027 2.956 3.040 3.019 3.224` |
| `mxfp4` | 2304 | 1152 | 1 | 1 | 2212.3 | 223.8 | **9.899×** | 10/10 | `9.931 9.909 9.907 9.913 9.899 9.896 9.898 9.842 9.788 9.833` |
| `mxfp4` | 2304 | 1152 | 1 | 32 | 276.4 | 56.9 | **4.811×** | 10/10 | `4.702 4.590 5.172 4.537 4.866 4.887 5.786 4.588 5.839 4.755` |
| `mxfp4` | 2304 | 1152 | 32 | 1 | 28433.0 | 7757.0 | **3.669×** | 10/10 | `3.674 3.694 3.687 3.663 3.664 3.663 3.669 3.671 3.668 3.661` |
| `mxfp4` | 2304 | 1152 | 32 | 32 | 2038.9 | 709.3 | **2.878×** | 10/10 | `2.803 2.896 2.747 2.924 2.870 2.939 2.820 2.842 2.886 2.937` |

## Kernel-only A B B A: Apple M1 Pro (NEON)

Same seven real expert matrices, 10 pairs/cell, clean run (1-min load `3.40` < 4.0). All 28 cells bit-identical, 0 void.

| Kind | N | K | M | w | Scalar (µs) | NEON (µs) | Median | Wins | Pairs 1–10 (A/B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `iq2_s` | 1152 | 2304 | 1 | 1 | 3080.5 | 541.2 | **5.694×** | 10/10 | `6.284 5.711 5.693 5.695 5.616 5.676 5.681 5.707 5.693 5.739` |
| `iq2_s` | 1152 | 2304 | 1 | 8 | 617.0 | 173.4 | **3.573×** | 10/10 | `3.527 3.635 3.966 3.549 3.624 3.689 3.589 3.443 3.543 3.556` |
| `iq2_s` | 1152 | 2304 | 32 | 1 | 20381.3 | 12078.8 | **1.689×** | 10/10 | `1.672 1.699 1.685 1.693 1.659 1.710 1.676 1.697 1.660 1.709` |
| `iq2_s` | 1152 | 2304 | 32 | 8 | 3715.8 | 2157.9 | **1.724×** | 10/10 | `1.740 1.722 1.685 1.724 1.704 1.740 1.724 1.733 1.735 1.723` |
| `iq2_xxs` | 1152 | 2304 | 1 | 1 | 2611.4 | 508.5 | **5.136×** | 10/10 | `5.142 5.181 5.138 5.133 5.132 5.147 5.129 5.121 5.138 5.119` |
| `iq2_xxs` | 1152 | 2304 | 1 | 8 | 519.8 | 158.4 | **3.308×** | 10/10 | `3.362 3.410 4.031 3.360 3.317 3.177 3.287 3.147 3.121 3.299` |
| `iq2_xxs` | 1152 | 2304 | 32 | 1 | 19967.2 | 11708.4 | **1.703×** | 10/10 | `1.705 1.702 1.713 1.701 1.681 1.736 1.681 1.715 1.689 1.718` |
| `iq2_xxs` | 1152 | 2304 | 32 | 8 | 3626.4 | 2067.9 | **1.752×** | 10/10 | `1.749 1.724 1.754 1.745 1.761 1.757 1.782 1.763 1.751 1.730` |
| `nvfp4` | 2304 | 1152 | 1 | 1 | 2029.9 | 360.2 | **5.625×** | 10/10 | `5.613 5.540 5.648 5.627 5.640 5.622 5.610 5.575 5.648 5.636` |
| `nvfp4` | 2304 | 1152 | 1 | 8 | 441.6 | 129.2 | **3.426×** | 10/10 | `3.333 3.515 3.439 3.355 3.477 3.413 4.272 3.492 3.353 3.375` |
| `nvfp4` | 2304 | 1152 | 32 | 1 | 19634.9 | 10609.7 | **1.846×** | 10/10 | `1.842 1.879 1.842 1.863 1.839 1.844 1.860 1.848 1.843 1.883` |
| `nvfp4` | 2304 | 1152 | 32 | 8 | 3328.5 | 1824.1 | **1.825×** | 10/10 | `1.809 1.823 1.823 1.838 1.816 1.912 1.826 1.830 1.818 1.963` |
| `iq2_xs` | 1152 | 2304 | 1 | 1 | 2993.2 | 545.6 | **5.488×** | 10/10 | `5.547 5.518 5.482 5.462 5.465 5.476 5.470 5.493 5.493 5.498` |
| `iq2_xs` | 1152 | 2304 | 1 | 8 | 594.8 | 171.1 | **3.474×** | 10/10 | `3.476 3.573 3.573 3.495 2.985 3.472 3.431 3.834 3.381 3.446` |
| `iq2_xs` | 1152 | 2304 | 32 | 1 | 20334.4 | 12064.9 | **1.685×** | 10/10 | `1.677 1.684 1.689 1.686 1.694 1.681 1.664 1.706 1.672 1.701` |
| `iq2_xs` | 1152 | 2304 | 32 | 8 | 3693.9 | 2128.7 | **1.734×** | 10/10 | `1.732 1.733 1.735 1.738 1.741 1.727 1.866 1.826 1.705 1.704` |
| `iq1_s` | 1152 | 2304 | 1 | 1 | 2565.8 | 376.7 | **6.794×** | 10/10 | `6.818 6.839 6.819 6.724 6.775 6.781 6.746 6.768 6.813 6.807` |
| `iq1_s` | 1152 | 2304 | 1 | 8 | 527.5 | 129.4 | **4.088×** | 10/10 | `4.209 4.068 3.998 4.019 4.108 4.049 4.063 4.107 4.160 4.122` |
| `iq1_s` | 1152 | 2304 | 32 | 1 | 19850.5 | 11574.8 | **1.721×** | 10/10 | `1.724 1.698 1.721 1.724 1.718 1.697 1.721 1.726 1.704 1.725` |
| `iq1_s` | 1152 | 2304 | 32 | 8 | 3604.2 | 2034.1 | **1.765×** | 10/10 | `1.751 1.747 1.787 1.769 1.745 1.774 1.749 1.776 1.762 1.795` |
| `q2_0` | 2304 | 1152 | 1 | 1 | 1466.6 | 402.7 | **3.644×** | 10/10 | `3.653 3.638 3.649 3.647 3.641 3.660 3.648 3.627 3.617 3.618` |
| `q2_0` | 2304 | 1152 | 1 | 8 | 322.1 | 138.3 | **2.369×** | 10/10 | `2.464 2.375 2.454 2.324 2.345 2.376 2.381 2.291 2.363 2.333` |
| `q2_0` | 2304 | 1152 | 32 | 1 | 19062.8 | 10068.5 | **1.891×** | 10/10 | `1.888 1.946 1.893 1.889 1.866 1.922 1.883 1.891 1.892 1.897` |
| `q2_0` | 2304 | 1152 | 32 | 8 | 3509.4 | 1755.6 | **1.992×** | 10/10 | `1.956 1.979 1.997 2.013 1.898 1.987 1.987 2.052 2.001 2.019` |
| `mxfp4` | 2304 | 1152 | 1 | 1 | 2135.4 | 330.2 | **6.469×** | 10/10 | `6.494 6.437 6.454 6.471 6.478 6.458 6.443 6.468 6.494 6.470` |
| `mxfp4` | 2304 | 1152 | 1 | 8 | 451.4 | 118.5 | **3.818×** | 10/10 | `3.883 3.743 3.803 3.898 3.818 3.867 3.714 3.826 3.755 3.817` |
| `mxfp4` | 2304 | 1152 | 32 | 1 | 19699.6 | 10713.9 | **1.831×** | 10/10 | `1.869 1.802 1.839 1.858 1.812 1.824 1.736 1.845 1.832 1.830` |
| `mxfp4` | 2304 | 1152 | 32 | 8 | 3552.1 | 1866.3 | **1.834×** | 10/10 | `1.808 1.846 1.723 1.963 1.823 1.797 1.877 1.938 1.965 1.744` |

## Whole-token in-process A B B A: Inkling 2 CPU decode (Ryzen 9 5900XT)

Interleaved `A B B A`, 10 pairs, `Inkling-2-Mini-UD-Q2_K_XL.gguf`, `Options{Quant: "int4", DirectLoad: true, NativeExperts: true, Backend: "cpu", KVQuant: "auto"}`, `GOMAXPROCS=32`, 4 warmup prompt tokens + 8 timed greedy decode tokens per arm. Every run matched full-logits SHA-256 `3eb66af0be5ebed1` with `VmSwap: 0 kB`.

| Pair | Scalar A1 (ms/tok) | Scalar A2 (ms/tok) | Scalar mean | AVX2 B1 (ms/tok) | AVX2 B2 (ms/tok) | AVX2 mean | Ratio (A/B) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2010.01 | 1895.91 | 1952.96 (0.512 tok/s) | 514.99 | 529.68 | 522.33 (1.914 tok/s) | **3.739×** |
| 2 | 1860.73 | 1598.23 | 1729.48 (0.578 tok/s) | 516.60 | 510.23 | 513.41 (1.948 tok/s) | **3.369×** |
| 3 | 1672.53 | 1697.61 | 1685.07 (0.593 tok/s) | 517.27 | 522.27 | 519.77 (1.924 tok/s) | **3.242×** |
| 4 | 1807.45 | 1515.33 | 1661.39 (0.602 tok/s) | 517.85 | 516.11 | 516.98 (1.934 tok/s) | **3.214×** |
| 5 | 1674.93 | 1642.72 | 1658.83 (0.603 tok/s) | 511.70 | 518.98 | 515.34 (1.940 tok/s) | **3.219×** |
| 6 | 1549.13 | 1649.31 | 1599.22 (0.625 tok/s) | 509.89 | 510.77 | 510.33 (1.960 tok/s) | **3.134×** |
| 7 | 1601.29 | 1526.05 | 1563.67 (0.640 tok/s) | 521.33 | 512.70 | 517.01 (1.934 tok/s) | **3.024×** |
| 8 | 1625.13 | 1586.18 | 1605.65 (0.623 tok/s) | 522.02 | 519.15 | 520.59 (1.921 tok/s) | **3.084×** |
| 9 | 1527.30 | 1675.32 | 1601.31 (0.624 tok/s) | 513.56 | 517.05 | 515.31 (1.941 tok/s) | **3.107×** |
| 10 | 1409.70 | 1328.10 | 1368.90 (0.731 tok/s) | 511.60 | 511.43 | 511.52 (1.955 tok/s) | **2.676×** |
| **Median** | | | **1632.24 ms (0.613 tok/s)** | | | **516.16 ms (1.937 tok/s)** | **3.174× (10/10)** |

Peak resident memory (`VmHWM` median across 20 runs per arm): scalar `4,289.6 MiB` vs AVX2 `4,288.3 MiB`.

## Note added 2026-12-16: the whole-token figure ran under the test binary's memory cap

The whole-token A B B A above (1,632.24 → 516.16 ms/tok, 3.174×) ran inside the `decoder` test binary, whose `TestMain`
sets a soft 8 GiB `GOMEMLIMIT` and forces `debug.FreeOSMemory()` every 3 s (`boundSuiteMemory` and `startMemReclaimer` in
the decoder package's suite main). No CLI runs with those settings, and they distort the timing, so do not quote 3.174× as
a whole-token speedup. The kernel-only figures, the bit-identity checks and the memory reading are not affected.

PT8's re-measure (`docs/measurements/pt8-inkling2-native-experts-cpu-2026-12-16`, results at commit `f70c19dbb`) ran with
the cap off and one model per process, on the same Ryzen 9 5900XT: native-expert CPU decode reads 1,634.4 ms/token at
v0.27.0 and 220.2 ms/token on `main` at `cdba13507` (aikit v2.2.4), about 7.4× between the two code points (timed in turn,
not interleaved), and 1.051× the re-packed load's 209.6 ms/token.
