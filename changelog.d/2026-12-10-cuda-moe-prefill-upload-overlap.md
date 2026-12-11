- **CUDA queues a MoE prompt's expert uploads under the expert kernels, on by default; two wrong results on an
  earlier build are unexplained.** On a cache miss the prefill uploaded the expert and waited for the copy before
  queuing its kernels. It now queues the copy on the upload stream and has the device wait for it, so the copy runs
  under kernels already queued; launch order and arithmetic are unchanged. Expert bytes in pageable memory (a `.giw`
  mapping, or `--moe-experts-unpinned`) are first copied to a pinned buffer. On Qwen3.6-35B-A3B (int4,
  `--ctx 32768`) on an RTX 2070 SUPER (8 GB), a cold 2,048-token prompt goes from 6.05 to 4.84 s (1.25×, faster in 10
  of 10 pairs, the same logits in every cell) and a cold 16,384-token one from 56.1 to 46.5 s. An earlier build of
  this change gave one gate cell with different logits and one served response with a different text, on 2026-12-09.
  Neither was reproduced in 490 cells since, a code read found the event protocol sound, and they are not explained.
  It ships on a maintainer decision of 2026-12-10, which treats the two results as a fluke. Record:
  `docs/measurements/pf5b-cuda-upload-overlap-2026-12-10`.
