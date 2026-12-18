- **The serving swap guard no longer trips on disk swap-in alone.** Swap-in over 32 MiB in 10 s now trips a running server
  only when something is also being written to swap in the same 10 s or the kernel reports memory pressure at WARN or
  above, and only swap-in over that limit at WARN keeps a tripped server shut; a trickle does not. On macOS, other processes reading their own pages back
  after a memory-hungry app exits tripped the guard at normal pressure and held every request at 503. The other trips
  and every threshold are unchanged, and a model load still aborts on swap-in alone. While the guard is tripped,
  `/health` and `/admin/status` now say `halted: true` with the guard's reason in `halt_reason` (and `halt_at`), and
  the 503 gives what tripped it instead of "swap grew past the guard threshold".
