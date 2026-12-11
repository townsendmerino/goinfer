- **A prompt sent again unchanged to a recurrent model is not read again.** A retry or a regenerate on a GPU-resident
  model that keeps a recurrent checkpoint (the Gated-DeltaNet and Mamba-2 hybrids, Qwen3.5 and Qwen3.6 among them)
  now restores the checkpoint saved at the end of the prompt and starts decoding from the logits kept beside it;
  nothing is prefilled. Before, it reused nothing: the live state already held the reply and cannot step back, and
  a restore at the prompt's end left no row to start decoding from. Served on an RTX 2070 SUPER (8 GB), re-sending a
  26,623-token prompt to Qwen3.6-35B-A3B took 115.2 s the day before the change and 2.6 s after it (single runs, a
  day apart; `docs/measurements/pf5b-cuda-upload-overlap-2026-12-10`). The cost is one row of logits beside each
  checkpoint (the vocabulary size × 4 bytes). A prompt with images and the batched-decode path are unchanged.
