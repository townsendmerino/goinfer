- **The memory guard refuses a CUDA load it cannot fit instead of shrinking a context that frees no host memory, prices `-backend
  webgpu` on a CPU-only binary at the CPU cache's precision, and `fit` reports what the guard priced.** A CUDA-resident load keeps its
  KV in VRAM, so when its host need (the weights and the build's packing) is over budget it is now refused; before, the guard pinned a
  smaller context and let it through (a tiny model needing 80 MiB of host memory against a 0.86 MiB budget was capped to 2075 tokens
  and admitted). A `-backend webgpu --kv f16` load in a binary built without WebGPU runs on the CPU, whose KV cache is f32, and is now priced
  that way: a 7B Qwen2's KV at its 32768-token window went from 1.75 GiB to 3.5 GiB, so a machine with between 1.75 and 3.5 GiB of room
  for the KV is now capped or refused instead of admitted at the full window (the maintainer approved both guard changes on 2026-12-05). `fit`
  (`FitQuery`, `FitQueryAvailable`) now reports a capped context's need as the guard priced it, the prefix-snapshot store included; a
  `.giw`'s KV as the KV alone (0 on a CUDA resident); and an answer priced against a recorded reading of 0 as memory unknown. Load's
  own decisions are otherwise unchanged. `Model.AdmitPrefillMemory` prices a request whose prompt plus max tokens overflows at the
  saturated size instead of zero, and refuses it.
