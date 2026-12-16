- **The swap guard trips on memory pressure and disk swap activity, and reopens by itself.** It used to trip on the
  server's compressed pages on macOS and on `VmSwap` under zram on Linux, both of which grow with no disk swap at all, and
  a server that tripped answered 503 until it was restarted. Serving now refuses new requests on critical kernel pressure
  (PSI on Linux), active disk swap I/O, a nearly full swap device that is still filling, or system swap growing 4 GB, and
  reopens after 30 s with none of those. A macOS load aborts on the same signals; a Linux load on a box with disk swap
  aborts when its own `VmSwap` grows 512 MB or PSI is critical. `GOINFER_SWAP_GUARD=N` sets the swap limit in MB. The
  fit guard's macOS available memory no longer counts active app memory: it is reclaimable memory plus half of inactive
  app memory, less 500 MiB. On Linux it honors cgroup v2 memory limits.
