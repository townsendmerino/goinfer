# KS9: are the 1.5B's prefill FFN workers busy at one-thread IPC at width 12 and 32? (2026-12-16)

## Registration (written before any cell)

**Question.** On current main, in the Qwen2.5-Coder-1.5B's prefill matrix products at 512 tokens, do the workers at matmul width 12 and 32 run at
the instruction rate one worker reaches alone (the row closes: the width costs nothing per worker), or are they stalled (lower IPC) or idle (not running)?

**Instrument.** `decoder/ks0_attribution_test.go:TestKS0_attribution`, built from main with KS9's test-only width switch
(`docs/measurements/ks9-x86-default-width-2026-12-03/ks0-width.patch`, applied locally, not committed), one process a cell,
`KS0_MODELS=1.5B` (Q4_K_M GGUF at `int4`, local NVMe), `KS0_DEPTHS=512`, `KS0_REPS=3`, `KS0_DECODE=1`, `GOMAXPROCS` at its default (32).
Widths 1, 12 and 32. Each width runs three processes:

- **trace**: Go execution trace and 100 Hz CPU profile, read by KS11's `analyse.py` (its operation map unchanged) inside the prefill windows.
  Busy fraction B(w) = the CPU time of the operation "matmul: int4 / int8 weights" ÷ (its wall × w).
- **perf**: `perf record -e cycles:u,instructions:u` at a fixed period, timestamps on the monotonic clock. IPC(w) = instructions ÷ cycles over the
  samples, inside the prefill windows, whose leaf symbol is one of aikit's W4A8 kernels; reported overall and per thread (threads holding at
  least 1% of those cycles).
- **plain**: neither, the control for both instruments' own cost.

The matrix products include q, k, v and o as well as the FFN; at the 1.5B's shapes the FFN (gate, up, down) is 88% of the int4 multiply-adds, so the
reading is taken as the FFN's.

**Reading rule, per width (12 and 32 read separately).**

- **Busy at one-thread IPC (closes the row at that width):** IPC(w) ≥ 0.90 × IPC(1) and B(w) ≥ 0.90.
- **Stalled:** IPC(w) < 0.80 × IPC(1). **Idle:** B(w) < 0.80. Either can hold with the other.
- **Ambiguous, parked:** any figure between 0.80 and 0.90 that does not fall under the two lines above.

**Amendment (2026-12-16 21:14 PST, while the cells ran and before any trace or counter was read; only first-token times had been seen).**
The KS9 registration of 2026-12-02 (the CPU-kernel task doc, § "KS9", in the private notes) has its own kill arm, found after the
rule above was written. It is the primary rule here; the rule above is reported beside it:

- **Closes into KS3:** at width 32, at least 24 of 32 threads busy (B(32) ≥ 0.75) and the W4A8 IPC within 20% of one thread's
  (IPC(32) ≥ 0.80 × IPC(1)). The 2026-12-02 arm named `GOMAXPROCS=1`; here the one-thread arm is matmul width 1 at `GOMAXPROCS` 32, which
  runs the same kernel on one worker.
- **Otherwise it stays open.** Width 12 is read the same way, as context.

**Validity.** A cell starting at a 1-minute load above 8.0 or with less than 4 GB available is void and re-run. The traced and perf cells' median time to
the first token must sit within 10% of the plain cell's at the same width, or that instrument's reading at that width is flagged as perturbed.
CPU boost is left as found and recorded; the clock is reported from cycles ÷ CPU time. IPC is per cycle, so it is read across clocks; the busy fraction
is not.

**Budget.** About 15 minutes: the width-1 cells are the long ones (about 15 s a pass).
