- **LFM2 and LFM3 keep one conversation per KV slot on CUDA and Metal, and CUDA reuses their prompt prefixes.** A
  short-conv layer's rolling conv window is now per-slot recurrent state, as a Gated-DeltaNet or Mamba-2 layer's is.
  So an LFM model takes the KV slots `--kv-sessions` asks for instead of one, and each conversation keeps its own slot
  and windows. On CUDA, with `--kv-host-bytes` on, an LFM request now takes and restores prefix snapshots, windows
  included; before, every LFM request there prefilled its prompt from zero. Output was correct before, and a restored
  prefix decodes bit-identical to a cold prefill. Each further slot costs the model's conv windows on top of its KV
  (624 KiB for LFM3-1.7B). LFM models still keep no recurrent checkpoint, so the checkpoint restore of a prompt re-sent
  unchanged does not apply to them.
