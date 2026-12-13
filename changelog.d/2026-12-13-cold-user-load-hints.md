- **`pull` says when the model it fetched would be refused here, and a safetensors directory is checked before its sidecar
  is written.** When the default load of a fetched model would be refused on this machine before it writes its sidecar,
  `pull` prints the refusal and `fit <path>` in place of a run command that would fail. A safetensors directory's load
  now runs the same memory check from its `config.json` that a `.gguf`'s runs from its header, and a refusal there ends
  the load instead of building the sidecar or falling back to the direct load (its expert working set is still priced
  only after the build). A CPU mixture-of-experts model that does not fit is no longer told to retry with
  `-stream-weights`, which does not help it. The sidecar build's log lines start `sidecar:`, not `stream-weights:`, and
  `fit -h` lists its flags, with what `-ctx` plans when it is not given.
