- **CUDA reads a MoE prompt faster through the expert cache: fewer launches, a batched router, and cached experts
  admitted first.** Three bit-identical changes to the prefill a MoE model takes on the expert cache
  (`--moe-cache-experts`), each graded on Qwen3.6-35B-A3B (int4, `--ctx 32768`) on an RTX 2070 SUPER (8 GB) and
  faster in 10 of 10 interleaved pairs at a cold 2,048-token prompt:
  - A slot table uploaded once for each layer of a pass replaces a 4-byte upload for every admitted expert, and the
    router's input norm and the shared expert run batched over the pass's rows: 12.39 → 11.49 s (1.08×), and
    152.7 → 145.4 s at 16,384 tokens (`docs/measurements/pf5a-cuda-moe-prefill-2026-12-09`).
  - The router's projection and top-k run over every row of a pass in one launch each, and a pass admits the experts
    already in the cache first. Admitting by ascending id evicted them before reaching them, so a prompt took no
    cache hits: 11.48 → 7.45 s (1.54×), and 145.4 → 113.3 s at 16,384
    (`docs/measurements/pf5b-cuda-moe-router-admission-2026-12-09`).
  - The grouped expert kernel carries four weight rows a warp instead of one: 6.67 → 6.06 s (1.10×), and
    61.2 → 56.1 s at 16,384 (`docs/measurements/pf5b-cuda-expert-tile-2026-12-09`).
