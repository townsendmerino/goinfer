- **Phi-3 mini at `q4k` decodes about 4× faster on an arm64 CPU.** Two matrix products that ran as plain Go loops on arm64
  now use the CPU's int8 dot-product instructions: the Q4_K weights of a `q4k` load, and int8 weights under per-32
  activation scales, which that load also uses for the file's Q5_K and Q6_K tensors. Outputs are bit-identical. Measured on
  an Apple M1 Pro at depth 128, Phi-3-mini-4k Q4_K_M went from 276 to 68 ms per token (median of 10 interleaved pairs, aikit
  v1.82.0 against these kernels), and its time to first token on a 128-token prompt from 33 s to 6 s
  (`docs/measurements/ks6-arm64-q4k-2026-12-02`). An arm64 core without those instructions runs as before. The aikit pin
  moves from v1.83.0 to v1.84.0.
