- **Resident speculative decoding and self-test fixes.** A greedy `--spec ngram` request on a GPU-resident model with
  concurrency on that could not take the device ran on the CPU, but still checked its drafts on the device, against another
  request's context: it returned wrong tokens and overwrote that request's cache. It now checks them on its own CPU cache.
  Under load, the same mode could read a token's logits after another request's token had overwritten the device's
  output buffer, and so emit that request's token; it now copies them first.
  A block-drafting request refused because the device was busy no longer discards the running request's pending
  recurrent-state update (Gated-DeltaNet models on CUDA), and it no longer switches that request to exact attention while
  it is refused. `/health` and `check --hardware` now keep one self-test result per backend and weight quant (a new
  `quant` key), so a GPU probe that declined one quant is no longer hidden by a later probe at another.
