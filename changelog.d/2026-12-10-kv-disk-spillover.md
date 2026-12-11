- **`--kv-disk-bytes` and `--kv-disk-dir`: prefix snapshots evicted from host memory can spill to disk (CUDA and
  Metal).** A GPU-resident model keeps prefix snapshots in host memory under `--kv-host-bytes` and drops the least
  recently used one when that budget is full. With `goinfer-serve --kv-disk-bytes N` (a byte count with an optional K,
  M, G or T; 0, the default, is off) an evicted snapshot is written to disk instead, and a later request that starts
  with the same tokens brings it back into host memory and restores it. `--kv-disk-dir` names the directory (default:
  `goinfer-kvsnap` under the system temporary directory). The library fields are `decoder.Options.KVDiskBytes` and
  `KVDiskDir`.
