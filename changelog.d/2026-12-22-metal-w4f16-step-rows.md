- **Metal's `W4F16` decode lane shares each weight read between the rows of a batched step.** A step that serves several clients, a
  prompt under 32 tokens or a speculative verify now reads the weights once for up to 4 rows, where the lane read them once per row.
  Output is bit-identical to single-token decode, and it allocates no new buffer. Against the same lane reading once per row, a step
  took 1.45x less time at 2 rows, 1.74x at 4 and 1.89x at 8, and a 16-token prompt 2.08x less (Qwen2.5-Coder-1.5B int4, Apple M1 Pro
  16 GB, in process, 10 of 10 interleaved pairs each).
