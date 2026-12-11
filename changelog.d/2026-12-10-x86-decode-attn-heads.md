- **Decoding at long context is faster on x86 CPUs: decode attention takes one worker a query head.** Off arm64, a
  decode step's attention was capped at 6 workers, the performance-core count of one Mac; it now takes one worker for
  each query head, up to `GOMAXPROCS`. On a Ryzen 9 5900XT (16 cores), decoding after a 3,900-token prompt is 1.45×
  as fast on Qwen2.5-Coder-0.5B and 1.20× on the 1.5B (the median of five interleaved pairs each). After a 128-token
  prompt it is level: 1.02×, 1.02× and 1.00× on Phi-3-mini. The logits are bit-identical and a decode stream's
  scratch is smaller. arm64 and prompt reading are unchanged. Record:
  `docs/measurements/ks5a-decode-attn-heads-2026-12-01`.
