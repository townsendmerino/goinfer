- **CUDA turns the expert cache on for a mixture-of-experts model whose experts do not fit the GPU.** With
  `--moe-cache-experts` left at its default, a CUDA load (including `--backend auto`) whose routed experts do not all fit
  in free VRAM now keeps them in host memory and caches the hottest on the GPU, as Metal already did, and says so in one line;
  before, it uploaded every expert until the driver ran out of memory, printed a goroutine stack and fell back to the CPU.
  `fit`'s CUDA row prices the experts and reports the expert cache when the build will use it. With
  `--moe-cache-experts=false`, or experts the cache cannot take, the load declines before any upload with a reason naming
  what to change. An out-of-memory decline no longer prints a stack, and a `--stream-weights` load no longer attempts a
  CUDA resident build. The default change was approved by the maintainer on 2026-12-16.
