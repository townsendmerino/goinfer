- **Long prompts read faster on x86 CPUs: attention may use 16 workers instead of 6.** The limit was the performance-core
  count of one Mac, applied to every CPU; it is now up to 16, no more than `GOMAXPROCS`, and arm64 keeps 6. On a Ryzen 9
  5900XT with its clock boost off, the first token after a 3,900-token prompt comes 2.04× as fast on Qwen2.5-Coder-0.5B
  (20.1 → 9.9 s), 1.36× on the 1.5B and 1.45× on phi3-mini, for 21 to 39 MiB more peak memory. At 512 tokens it is
  1.25×, 1.07× and 1.03× for 18 to 53 MiB. Both stay inside the 256 MiB the load-time memory check already reserves. The
  output is bit-identical. Record: `docs/measurements/ks12-x86-prefill-attn-cap-2026-12-04`.
