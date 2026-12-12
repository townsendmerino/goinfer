- **A default load of a `.gguf` runs its checks before it writes its sidecar, and `fit` prices that load.** On darwin and
  linux a `.gguf` loads through a sidecar `.giw` written beside it on first use. The checks that load makes (KV and
  scratch against available memory, and a CPU MoE's predicted decode rate against the 2 tok/s floor) ran only once the
  model-sized file was on disk; they now run first, on the `.gguf`'s header, so a load they refuse is refused before
  anything is written, with the same refusal. Four loads can still be refused after the write: a GPU load that falls
  back to the CPU, a safetensors directory, a load whose available memory falls during the build, and a CPU MoE
  predicted just under the floor (the header's rate is an upper bound of the one computed on the built file, priced at
  the width each quant stores). A CPU load whose mapped weights are larger than available memory prints
  one warning with both figures before the build starts, then loads. The "transcoding" line states the projected size
  of the file instead of "~model-size". The swap guard watches the sidecar build as it watches the load, at the same
  thresholds, and a trip cancels the build and removes the partial file; `goinfer-chat` with a baked-in model prints
  that the guard is not armed for that load. `--accept-slow` now builds the sidecar of a MoE under the floor: the
  build's self-check used to make the refusal the flag waives. `fit`'s `cpu` line for a `.gguf` with no sidecar is the
  load a default `--model` makes, read from the header without loading (it used to price the direct build, which could
  refuse a model the default load takes, or admit one it refuses); the new `fit -direct-load` prices the direct build.
  `fit`'s first line says when its context is its own default. An existing sidecar of a MoE under the floor is no
  longer taken for one that does not load and rebuilt, and a sidecar built for a GPU backend is no longer held to the
  CPU floor by its self-check. A swap-guard trip while a safetensors directory's sidecar is built
  ends the load; it does not fall back to the direct load. No threshold or default changed.
