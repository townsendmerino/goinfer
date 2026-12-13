- **An interrupted first load no longer leaves a model-sized temporary file behind.** Ctrl-C or SIGTERM while `chat` or
  `serve` converts a `.gguf` into its `.giw` sidecar now stops the conversion and removes its temporary file, where before
  the file stayed on disk until the same load ran again; a second Ctrl-C still exits at once. `cache prune-sidecars` lists
  any such file left by a build that is no longer running, with its size. `fit -profile` now prices the load `fit`'s cpu
  line prices (through the sidecar a `.gguf` builds first, and the direct build with `-direct-load`), so the two agree;
  `fit -measure` without `-ctx` on the CPU loads at the context the load would take instead of being refused at the
  model's whole window.
