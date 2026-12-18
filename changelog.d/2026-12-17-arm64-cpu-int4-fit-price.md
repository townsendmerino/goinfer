- **The memory check no longer doubles the price of an int4 model on an arm64 CPU.** A `--backend cpu` load keeps one copy of each
  int4 matrix, but the check priced two, so on Apple Silicon and other arm64 machines it could refuse, or cap the context of, a
  model that fits. It now prices the one copy. Loads for another backend are priced as before.
