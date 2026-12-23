- **Metal native GPU kernels for `IQ1_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, and `IQ4_XS`:** Extended
  `internal/runtime/nativetab` with `MetalBlob()` and `MetalKernels` (preserving CUDA's `Blob()` and `Kernels`
  unchanged) and added Metal MoE expert (`_moe`, `_moe_wacc`) and dense f32-activation (`_f32`, `_f32_resid`,
  `_f32_bias` with scalar `outScale`) GEMV kernels for all five GSQ-RCO low-bit GGUF formats, wired into Metal's
  `NativeExperts` path.
