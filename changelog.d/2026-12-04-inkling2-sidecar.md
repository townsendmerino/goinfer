- **Inkling-2-Mini runs from its `.giw` sidecar on CUDA, with or without `--moe-cache-experts`.** A `.gguf` of the `inkling2` /
  `inkling2_loop` family takes the default sidecar route like the other families (each physical layer stored once, the looped
  visits sharing it), and the CUDA resident and its expert cache load from it bit-identically to `-direct-load`. On the RTX 2070
  SUPER the int4 sidecar of `Inkling-2-Mini-Q8_0.gguf` is 15.2 GB, built once in 30 s at a 3.2 GB peak; a load then takes 11 s
  instead of 33 s, and the process's own memory (anonymous plus pinned) falls from 29.4 GB to 13.9 GB, or to 0.5 GB with
  `--moe-experts-unpinned` (decode 13.1 tok/s instead of 14.9).
