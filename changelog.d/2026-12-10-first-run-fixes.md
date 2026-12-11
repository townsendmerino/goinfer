- **First-run fixes from a cold-user pass over v0.26.0** (Linux, CPU only, 15.5 GB of RAM):
  - `goinfer-chat pull` reads the GGUF's header before the transfer and warns when the disk will hold the download
    but not the `.giw` sidecar the first `--model` load writes beside it.
  - `goinfer-chat fit` takes a short name, a `demo:` or an `hf:` reference and never downloads: it plans the copy
    `pull` left in the cache, and refuses one that is not on disk with the `pull` command to run. Before, a short
    name failed on a missing `config.json`, and `hf:` or `demo:` downloaded the checkpoint first.
  - `tokenizer.Load` on a `.gguf` reads the tokenizer from the file's header. Before, it read the whole file and
    failed with a JSON parse error.
  - The `--stream-weights` refusal for a sidecar that does not fit the disk no longer suggests `--direct-load`,
    which that route ignores; it says to drop `--stream-weights` to load with no sidecar.
  - The swap guard prints each source's baseline at startup, and on Linux says when a source cannot trip because
    less swap is free than its threshold. No threshold changed.
  - The startup banner names `--log-requests`, the one-line-per-request log, which stays off by default.
