- **A Q4_K `.gguf` too large to load directly uses its sidecar again instead of being refused.** On CUDA, and on
  Metal for Phi-3 and Phi-4, such a file loads as stored by default, which needs more memory than loading it through a sidecar `.giw`, so a model that used to load could
  be refused with no mention of the way that worked. When the memory check would refuse the direct load and the sidecar passes it,
  the load now takes the sidecar (building it once if needed) and prints a note. Where the direct load fits, nothing changes.
