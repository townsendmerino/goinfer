- **A Q4_K `.gguf` loads directly on Metal and CUDA.** With no `--quant`, a `.gguf` whose layers hold Q4_K tensors now
  loads as stored at `--quant q4k` instead of first building an int4 sidecar `.giw`: no extra file on disk (1.1 GB for a
  1.5B model) and a 2-3x faster start. Decode is slower than the int4 sidecar (0.88x on an RTX 2070 SUPER, 0.73x on an
  Apple M1 Pro, measured in `docs/measurements/gap-cuda-gguf-vs-giw-2026-12-18` and
  `docs/measurements/gap-metal-gguf-vs-giw-2026-12-17`). `--quant int4` keeps the sidecar. The CPU, safetensors
  directories, `--stream-weights` and an explicit `--quant` are unchanged.
