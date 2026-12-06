- **Fixed: Metal backend q4k batch/hidden-state, error handling, KV pool and resource-cleanup bugs.**
  - `--quant q4k` models on Metal now preserve each token's base buffer offset in `q4kGemv` and dispatch the f32 final
    norm in `ForwardBatch` / `ForwardN`, instead of overwriting row 0 and feeding int8 activations into the f32 LM head.
  - `HiddenLast` on Metal `--quant q4k` models now reads the f32 final-norm output instead of returning all zeros.
  - `ForwardSample` on Metal now stops the pipelined executor, resets recurrent state at position 0, and surfaces
    command-buffer aborts instead of swallowing them; `prefillPass.moeBlock` no longer clears `execErr` before returning.
  - `HiddenLast` and `ResidualAll` now stop the executor and map KV through `kvWrite` (returning `ErrKVPoolFull` on a
    stopped slot instead of panicking), `ForwardBatch` validates embedding lengths before advancing KV, and `kvWrite`
    validates slot standing before retiring window blocks.
  - `resetRecurrentSlot` invalidates a held recurrent checkpoint for the reset slot, `SetAdapter` clears any previously
    bound LoRA adapter on error, and compute-time LoRA on `k_proj` is also applied to the V slot on Gemma 4 `k_eq_v`
    layers.
  - `Encoder.DrainPool` releases its OS thread pin, `Device.NewSharedEvent` tracks the event in the device object
    ledger, and error paths in `newEG2Ops`, `gridVAccel.run`, and `newPrefillPass`/`begin` release opened encoders and
    scratch buffers.
