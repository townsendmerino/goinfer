- **Fixed: with the opt-in MoE batched step on, a repeated prompt of 16 to 31 tokens now matches its first run on Metal.** The first run
  used the batched prefill pass; the repeat, which reuses every position but the last, ran that last token on decode's kernels, so its
  logits could differ. Both take the pass now.
