- **Faster int4 CPU prefill on amd64: prompts go through a wider tile, in pieces that fit the L2 cache.** aikit v1.86.0 unpacks each
  int4 weight row once per panel of prompt rows. Outputs are bit-identical and decode speed is unchanged. On an AMD Ryzen 9 5900XT at
  12 workers and 512 prompt tokens, time to first token is 1.422× faster on Qwen2.5-Coder-0.5B and 1.649× on the 1.5B (10 of 10
  interleaved pairs each, `docs/measurements/ks9-amd64-w4a8-tile-2026-12-03`). Together with the activation fan-out, at the default 32
  workers and a steady 3.3 GHz clock (CPU boost off), first token is 2.0× faster on the 0.5B and 2.1× to 2.6× on the 1.5B at 128 and 512
  tokens (4 of 4 pairs each, `docs/measurements/ks9-x86-default-width-2026-12-03`).
  **If your CPU cannot hold its clock with every thread busy, set `GOMAXPROCS` lower.** On that same machine with boost on, 32 busy threads
  pull the clock down to about 1 GHz, and at the default width short prompts became slower than before (up to 2.6× the time to first
  token at 128 tokens). `GOMAXPROCS=12` made first token 1.7× to 2.8× faster than the default there. On a CPU that holds its clock, leave
  it alone: 12 workers took 1.2× to 1.3× as long as 32. Peak memory in the first seconds after a load can read up to about 37 MiB higher, because a
  faster prompt overlaps with memory the loader has not yet returned. The aikit pin moves from v1.85.0 to v1.86.0.
