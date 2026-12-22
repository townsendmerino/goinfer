- **A Q4_K `.gguf` loads directly on CUDA.** With no `--quant`, a `.gguf` whose layers hold Q4_K tensors now loads as stored
  at `--quant q4k` instead of first building an int4 sidecar `.giw`: no extra file on disk (1.1 GB for a 1.5B model) and a
  3x faster start. Decode is slower than v0.27.0's int4 default: 0.86x on Qwen2.5-Coder-1.5B on an RTX 2070 SUPER (265.8 to
  228.1 tok/s, `docs/measurements/release-check-v0.27.0-2026-12-22/README.md`). `--quant int4` keeps the sidecar and v0.27.0's
  speed. A file with rows that Q4_K's 256-weight blocks do not divide (Qwen2.5-Coder-0.5B's are 896 wide, Gemma 3 1B's 1,152)
  keeps the int4 sidecar by default: at `q4k` those rows run as int8, which is slower on CUDA, most of all on prompts. On Metal
  a Phi-3 or Phi-4 `.gguf`, whose default already is `q4k`, also loads directly; every other one keeps its int4 sidecar, which
  decodes faster there. The CPU, safetensors directories, `--stream-weights` and an explicit `--quant` are unchanged.
