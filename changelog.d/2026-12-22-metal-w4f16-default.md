- **Changes output. Metal decodes dense int4 models faster, on the `W4F16` lane.** Dense layers now multiply 4-bit weights by
  half-precision activations, where they quantized the activations to int8 first (`W4A8`). Decode ran 1.29x faster on
  Qwen2.5-Coder-1.5B, 1.27x on the 0.5B, 1.23x on Hunyuan 0.5B and 1.18x on Qwen3 1.7B (Apple M1 Pro 16 GB, in process, 10 of 10
  interleaved pairs each). All four passed the non-inferiority gate against `W4A8`, with a lower KL divergence from the reference,
  and it allocates no extra memory. MoE, recurrent, sandwich-norm (Gemma), `q4k` and int8 models keep their lanes.
  `GOINFER_METAL_DECODE_LANE=w4a8` goes back.
