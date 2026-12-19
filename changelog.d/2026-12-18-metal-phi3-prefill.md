- **Phi-3-mini reads prompts faster on Metal.** Models with an attention head dim of 96 now run the prompt pass on the
  same fast attention kernel as head dims 64 and 128: on an Apple M1 Pro, Phi-3-mini at `--quant q4k` gives its first
  token after a 512-token prompt in 1.46 s instead of 1.70 s. Output can differ slightly from the last release, because
  the kernel adds in another order; it passed a registered fidelity gate against the old kernel
  (`docs/measurements/pf10-steel-vs-fused-gate-2026-12-18`). `--exact-prefill` still gives the exact path. The
  Phi-3-mini-4k GGUF measured here gives unusable replies to prompts past about 2,250 tokens, with or without this change.
