- **Long prompts read faster on CPU: prefill attention keeps every worker busy.** For a prompt of 512 tokens or more,
  attention is handed out in (query head, row tile) units instead of a fixed run of heads a worker, which left workers
  idle whenever the heads did not divide evenly (the 14 heads of Qwen2.5-Coder-0.5B kept 5 of 6 workers busy, or 7 of 12).
  aikit moves to `github.com/townsendmerino/aikit/v2 v2.1.1-0.20261209074132-4305f635f55a`, whose fused attention tile
  folds 32 rows at a time, stops a key block at the last key its rows can see, and has NEON kernels for its softmax
  passes. The first token after a 3,900-token prompt comes 1.54× as fast on the 0.5B on an Apple M1 Pro (9.5 → 6.2 s) and
  1.47× on a Ryzen 9 5900XT at 12 threads (8.3 → 5.7 s); the 1.5B gains 1.16× and 1.08×, and at 512 tokens the 0.5B, the
  1.5B and Phi-3-mini gain 1.05× to 1.25×. Outputs are bit-identical and each prefill allocates less. Record:
  `docs/measurements/pf8c-prefill-attn-units-2026-12-09`.
