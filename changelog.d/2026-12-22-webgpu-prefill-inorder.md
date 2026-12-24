- **WebGPU int4 prompts process faster on NVIDIA and Metal; the low bits of their output change.** A prefill pass adds a
  row's group sums in index order instead of the decode kernel's order. On Qwen2.5-Coder 1.5B at int4, a 1,052-token
  prompt takes 0.56 s instead of 1.47 s on an RTX 2070 SUPER (2.6×), a 4,096-token one 4.7 s instead of 8.0 s (1.7×),
  and the 1,052-token one 4.0 s instead of 4.5 s on an M1 Pro (1.13×). Same-process interleaved pairs, every pair won,
  2026-12-22. Prefill no longer matches row-by-row decoding bit for bit there, so it was graded against the float32
  model instead, on text and image prompts: within its 2-point limit. A turn that adds fewer than 8 tokens now takes a
  prefill pass too; one added token costs 14 ms instead of 6 ms on the RTX 2070 SUPER and 132 ms instead of 22 ms on the
  M1 Pro, once a request. Intel follows in its own entry; AMD and other adapters are unchanged. No optional WebGPU
  feature is needed.
