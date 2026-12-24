- **`server.NewHandler` honours the KV flags.** A handler served in process parsed `--kv-share off`, `--kv-host-bytes`
  and `--kv-disk-bytes` and ignored them, and never ran the background demotion `--kv-idle-demote` asks for. It now
  derives these settings as `goinfer-serve` does and runs the demoter until `Close`. For a program that embeds the
  handler, a GPU-resident model therefore gets the default `--kv-host-bytes auto` budget where it had none: it keeps
  prefix snapshots in host memory, and the fit check at load counts that budget (`--kv-host-bytes 0` keeps the earlier
  behaviour). The handler has no listener to judge, so there only `--kv-share off` turns sharing off.
