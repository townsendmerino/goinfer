- **`serve` and `goinfer-chat` now say when `--spec ngram` will not be used.** A model that cannot speculate printed "speculative:
  n-gram" at startup and then decoded every request plainly. The features line now reads, for example, "speculative: n-gram asked for,
  not used (a sliding attention window cannot be rolled back)". It covers every load that declines: models with a sliding window
  (Phi-3-mini-4k, Gemma 2 and 3, and others) or recurrent state, and loads where checking a draft costs as much as decoding it (a
  model on a WebGPU device, a mixture-of-experts model paged on Metal). `serve` with both `--spec ngram` and `--drafter` says the
  drafter is the one in use, and `goinfer-chat --draft` gets the same message. Only the messages change.
