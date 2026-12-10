- **Long prompts read a little faster on CPU: prefill's row operations use every worker.** In a batched prefill the
  norms, RoPE, the residual adds and the projections' bias adds ran one row after another on one goroutine; they are
  now handed out by rows to the workers the feed-forward activation already uses. The first token after a 512- to
  3,900-token prompt comes 1.03× to 1.08× as fast on a Ryzen 9 5900XT at 12 threads (Qwen2.5-Coder-0.5B and 1.5B,
  Phi-3-mini; 20 of 20 pairs). Outputs are bit-identical on amd64 and arm64. On an Apple M1 Pro the timed window did not
  show a reliable gain: 14 of 20 pairs faster, 1.02× to 1.07× in four cells and the 1.5B at 3,900 tokens slower in a
  window where the machine itself slowed; a recheck of that cell read no difference.
  Record: `docs/measurements/pf8d-prefill-row-fanout-2026-12-09`.
