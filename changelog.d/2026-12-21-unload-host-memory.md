- **Unloading a served model returns freed Go and CUDA-driver host memory to the OS.** When the last registry entry
  holding a model finishes draining (`POST /admin/models/unload`, the web UI, or `--keep-alive`), `goinfer-serve` stops
  any idle timer, drops the entry's tokenizer and session caches, and returns freed Go heap spans to the OS; on Linux
  CUDA, tearing down a device context that loaded kernels also calls glibc `malloc_trim(0)` so per-thread arenas used by
  `libcuda`'s PTX compiler do not accumulate across OS threads. Across a 20-cycle dual-model CUDA unload/reload soak on
  an RTX 2070 SUPER (`Qwen2.5-Coder-1.5B` and `Llama-3.2-1B`), unloaded host anonymous RSS fell from 1.41–1.95 GiB to
  58–146 MiB and peak `VmHWM` fell from 4.14 GiB to 2.57 GiB
  (`docs/measurements/cuda-agent-and-drain-2026-12-20/README.md`).
