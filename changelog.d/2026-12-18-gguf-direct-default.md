- **A Q4_K `.gguf` loads directly on CUDA.** With no `--quant`, a `.gguf` whose layers hold Q4_K tensors now loads as stored
  at `--quant q4k` instead of first building an int4 sidecar `.giw`: no extra file on disk (1.1 GB for a 1.5B model) and a
  3x faster start. Decode keeps int4's speed on Qwen2.5-Coder-1.5B (271 against 268 tok/s, served, on an RTX 2070 SUPER, 8 GB).
  It is slower on a model whose row widths are no multiple of 256, which Q4_K blocks do not fit: 0.79x on Qwen2.5-Coder-0.5B
  and 0.83x on Gemma 3 1B. `--quant int4` keeps the sidecar and v0.27.0's speed. On Metal a Phi-3 or Phi-4 `.gguf`, whose
  default already is `q4k`, also loads directly; every other one keeps its int4 sidecar, which decodes faster there.
  The CPU, safetensors directories, `--stream-weights` and an explicit `--quant` are unchanged.
