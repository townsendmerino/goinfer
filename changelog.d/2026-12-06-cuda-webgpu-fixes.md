- **Fixed: CUDA drafter/LoRA/pinned-memory bugs and WebGPU LoRA use-after-free/K=V ordering.**
  - CUDA block drafter (`ExtendContext` and `DraftBlock`) now passes `ArgNull()` as the 15th argument (`qTempRows`) to
    `rope_kv_batched` instead of two 4-byte `float32(0)` scalars (16 arguments), avoiding an out-of-bounds read into a
    device pointer.
  - CUDA `AttachDrafter` now declines targets with an int8 KV cache (`kvI8`), matching the existing f16 refusal.
  - CUDA and WebGPU compute-time LoRA on `k_proj` now reaches `V` on `attention_k_eq_v` (Gemma 4 K=V) layers instead of
    copying/normalizing `V` from `K` before the `k_proj` LoRA delta is applied.
  - CUDA `packStackPinned` closes `srcW` before panicking if `srcS` mapped-host allocation fails.
  - WebGPU `DecodeRunner.SetAdapter` resets `r.steps = r.baseSteps` before returning on validation errors (`actG32` or
    layer-count mismatch), avoiding a use-after-free against the previous adapter's released bind groups.
