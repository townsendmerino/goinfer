- **A `--spec ngram` that a model cannot use no longer costs anything.** It used to hold a GPU-resident model to one generation at a
  time and to turn the reasoning budget off, even where no request speculated. `serve` now decides once, at load, whether the model uses
  n-gram speculation, and where it does not it batches, plans memory and limits reasoning exactly as without the flag; `goinfer-chat`
  keeps its reasoning budget the same way. Sliding-window models whose decode the backend batches gain the most: the int4 and int8
  dense ones on CUDA (Gemma 2, 3 and 4, Phi-3-mini-4k and others) and the dense Gemma 4 models on Metal. A model that does speculate,
  and one with a `--drafter`, run as before.
