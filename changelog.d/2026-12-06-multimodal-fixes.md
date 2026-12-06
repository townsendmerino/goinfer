- **Fixed: vision tower post-Close use-after-unmap, multimodal preprocessing/prompt guards, WAV parsing and Whisper/audio edge cases.**
  - Vision towers (`Gemma4Encoder`, `Qwen3VisionEncoder`, `GlmOcrVisionEncoder`, `QwenVisionEncoder`) now reject
    `Weights`, `FinishHidden`, `DeepstackFromHidden`, and `GPUWeights` after `Close` instead of dereferencing unmapped
    memory, panicking, returning empty weights, or re-mapping the checkpoint. `Gemma4Encoder.Close` also clears
    `embedderProjW`.
  - `Gemma4Encoder.FinishHidden` / `averagePool` rejects negative `positionIDs` instead of panicking on a negative
    bucket index; `PixtralPatchify` rejects non-positive `patch`/`channels`/`h`/`w` instead of dividing by zero;
    `Siglip2NaFlexEncoder.Forward` rejects negative grids instead of panicking in resize taps.
  - `embeddinggemma2.Encoder.EnableVision` closes the loaded vision encoder on a hidden-size mismatch error instead of
    leaking its mmap.
  - `multimodal.QwenASRPrompt` encodes `system` and `language` as literal segments (`Special: false`) so untrusted text
    cannot inject special tokens such as `<|im_end|>` or `<|audio_pad|>`.
  - `LoadPixtralPreprocessConfig`, `PixtralPreprocess`, and `LoadLfm2VLPreprocessConfig` reject zero `image_std`
    channels instead of producing `Inf`/`NaN` pixels; `parseWAV` clamps chunk sizes in `uint64` to avoid 32-bit
    overflow.
  - `whisper` `attempt.avgLogprob()` returns `-Inf` (not `NaN`) when no tokens were generated, `sampleFrom` never falls
    back to a masked (`-Inf`) token, and `Gemma4AudioConfig.validate` requires `ContextLeft >= 2`.
