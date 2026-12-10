# PF8g: Phi-3-mini's prefill writes its K/V on one goroutine

<!-- citations-at: ff457198a -->

**Status: graded 2026-12-09. All four conditions of the rule hold, so under it the change ships. The rule was committed and pushed
before the window started (`8155c3bda`, window 23:25 to 23:50 PST) and is unchanged; everything from "Result" down was added
after the window ran.**

**Answer.** Phi-3-mini's prefill attention had one goroutine running for 43% of its wall time at 512 tokens because the batched
walker wrote each layer's K/V one row at a time on one goroutine. Writing the rows through the row fan-out takes 3.2% off
Phi-3-mini's first-token time at 512 tokens on a Ryzen 9 5900XT at 12 threads (4.117 to 3.995 s, 10 of 10 pairs faster), with
the same bits, the same bytes allocated and the same peak memory. At 3,900 tokens the write is 1.3% of the prefill and the change
reads 1.00x; the Qwen2.5-Coder models, whose K/V rows are 12 times narrower, read 1.02x (0.5B) and 0.99x (1.5B).

## Question

Phi-3-mini's CPU prefill attention had one goroutine running for 43% of its wall time at 512 tokens on a Ryzen 9 5900XT at
`GOMAXPROCS=12` (PF8d: 6.9 goroutines running on average inside attention, against 10 to 11 for the Qwen models). Where does
that serial time go, and does removing it make the prefill faster?

## What the profile says (pricing readings, under the timing lock, one process a reading set, decide nothing)

PF8d's `instrument.patch.txt` with this directory's `instrument.patch.txt` on top of it (four more regions inside the attention
operation: the K/V write, the kv-head gather, the unit hand-out, the whole attend call), read with PF8d's `opcpu.py` and
`ops_regions.py`, Phi-3-mini at 512 tokens, Ryzen 9 5900XT, 12 threads, three passes, from the
execution trace:

| region of attention | wall, ms per prompt token | share of attention wall | goroutines running |
|---|---:|---:|---:|
| the K/V write (`Cache.Append`, row by row) | 0.285 | 42% | 1.0 |
| the unit hand-out (`kvAttend.f32Heads` units) | 0.335 | 49% | 11.5 |
| the kv-head gathers | 0.064 | 9% | 7.4 |

The K/V write is 3.6% of the prefill's wall time and has one goroutine running for 99% of its wall; the attention operation
as a whole has one goroutine running for 43% of its wall. The hand-out itself, which PF8c cut into (head, row tile) units, keeps
11.5 of 12 goroutines busy. The other machines read the same shape: an Intel Core i5-8257U at 8 threads, the K/V write is 21% of
attention's wall (one goroutine); an Apple M1 Pro at 3,900 tokens, 1.8%.

**Cause.** `walkBatchAttention` stored a batch's K/V one row at a time (`Cache.Append` in a loop over the rows) on the walker's
goroutine. Phi-3-mini has 32 kv heads of 96 (no kv sharing), so its K/V row is 3,072 floats, 12 times a Qwen2.5-Coder-1.5B's
(256), and the write is 2 x 512 x 12 KiB of fresh memory a layer, copied and first-touched by one goroutine. The write's cost
grows with the prompt and attention's with its square, so the share falls with depth: at 3,900 tokens it is under 2% of
attention on the M1 Pro.

## Change

`Cache.AppendRows` takes a batch of positions and leaves the cache as row-by-row `Append` would (stored rows, capacities, growths
and when they happen, position count: `TestCache_appendRowsMatchesAppend`), copying a global f32 or f16 layer's rows through
`parallelRows`, the row fan-out PF8d added. Ring and int8 layers go through `Append` row by row. The walker's loop is replaced; no
switch selects the old form.

## Rule, written before the run

**The decision.** Whether CPU prefill takes the branch's `Cache.AppendRows` (`ff457198a` merged with main at `e2e73bf6b`),
against main at `e2e73bf6b`.

It is meant to change no output, so it is held to the repository's four-condition rule for a bit-identical speed change:

1. **Same bits.** PF8c's `hash.sh` gives the same FNV-64a hash of the last-row prefill logits from the old build and the new one
   for every model, prompt and depth it runs: on the Ryzen 9 5900XT at `GOMAXPROCS` 12 and 32 (24 of 24), on the Intel laptop
   at its default, on the Apple M1 Pro at its default (12 of 12).
2. **Memory not higher.** Go bytes allocated in a timed prefill not higher by more than a closure's worth (the fan-out allocates
   its closures, tens of KiB a prefill), and the peak resident set of a one-prompt Phi-3-mini process at 3,900 tokens (no
   warm-up, one generation; three processes an arm, interleaved) not higher in the new build by more than 1%. The change holds no
   buffer.
3. **Faster on at least 9 of 10 timed pairs** in the cell the mechanism acts in: Phi-3-mini at 512 tokens, 10 matched pairs.
4. **It replaces code:** yes by construction (the per-row loop in the walker).

No-regression cells, also timed and reported: Phi-3-mini at 3,900 tokens, Qwen2.5-Coder-0.5B and 1.5B at 512. Each must show a
median ratio of at least 0.99 (not slower by more than 1%). They do not have to be faster: the Qwens' K/V rows are 12 times
narrower, and the share at 3,900 tokens is small.

| outcome | what follows |
|---|---|
| all four hold, no no-regression cell below 0.99 | it ships (changelog fragment, PR with auto-merge) |
| a hash differs | it does not ship |
| memory is higher under condition 2 | it does not ship as it is |
| 8 of 10 pairs on the Phi-3-mini 512 cell, no cell's median below 0.99 | parked: opened without auto-merge, the maintainer decides |
| 7 or fewer of 10, or a no-regression cell's median below 0.99 | it does not ship as it is |

The median ratio of the Phi-3-mini 512 cell is also reported against the default speed bar (1.02x); the four-condition rule
overrides it for a bit-identical change. Expected size: the write is 3.6% of the prefill's wall on this machine, so at most
about 3%, and less than that by what the fan-out cannot recover.

**Design.**

- **Tier:** day. **Testing tier 1:** the real checkpoints at the prompt lengths the profile used (the f32 attention path starts at
  512 tokens). Tier 0 carries the equivalence: `TestCache_appendRowsMatchesAppend`.
- **Machine:** the Ryzen 9 5900XT (16 cores, 32 threads, 64 GB) at `GOMAXPROCS=12`, its frequency settings as found and printed in
  the window's header (at its default 32 threads with boost on its clock collapses; no timed cell runs there).
- **Cells:** Phi-3-mini at 512 and at 3,900 tokens, Qwen2.5-Coder-0.5B and 1.5B at 512 (`models.sh` of PF8c, the Q4_K_M files).
- **Interleaving:** A F F A in one session, one process each, five timed readings a process after the harness's warm-up and an
  untimed pass (`pfaudit_test.go.txt` of PF8c), under the exclusive timing lock (`window.sh`). Reading j of A's i-th process is
  matched with reading j of F's i-th: 10 pairs a cell (PF8c's `pairs.py`); nothing is pooled.
- **Cell validity:** `repotool void-rule` through PF8c's `cell.sh`: start only with the 1-minute load average not above half the
  core count (16 cores, so 8.0) and the available memory not below the need, void when system swap grows at all, plus all-CPU
  busy not above 5% over 3 s. A void process voids its cell, which runs again whole, once, after the others.
- **Never-swap:** the void rule's swap term.
- **Stopping rule:** fixed N, one window, no early stop, no second window because of how the first reads.
- **Cost:** about 40 minutes of lock time (16 timed processes, then six memory processes). Each log opens and closes with its
  wall-clock time.

## Result

| condition | Ryzen 9 5900XT, `GOMAXPROCS=12` | other machines |
|---|---|---|
| 1. same bits | 24 of 24 hashes, at `GOMAXPROCS` 12 and 32 (`amd64/hash.log`) | 12 of 12 on an Apple M1 Pro (`arm64/hash.log`), 12 of 12 on an Intel Core i5-8257U (`intel-i5-8257u/hash.log`) |
| 2. memory: Go bytes allocated in a timed prefill | 873.6 MB both arms at 512 (Phi-3-mini), 6,262.8 to 6,262.9 MB at 3,900; mallocs up by about 500 (512) and 1,000 (3,900) | |
| 2. memory: peak resident set of a one-prompt process at 3,900 | 5,834,492 to 5,838,124 KiB (A, three processes) against 5,836,376 to 5,844,592 KiB (F): +0.1% at most | |
| 3. faster pairs, Phi-3-mini at 512 | 10 of 10 | |
| 4. replaces code | yes | |

No no-regression cell is below 0.99 (the lowest, the 1.5B at 512, reads 0.991 as the ratio of arm medians and as the median of its
pairs). The Phi-3-mini 512 cell's 1.03x is also above the default 1.02x bar. First row of the outcome table.

### Times

Seconds to the first token, the median of an arm's ten readings (`amd64/window.log`, A F F A, five readings a process, PF8c's
`pairs.py`); a pair's ratio is old over new. Busy CPUs is the process's CPU time over its wall time.

| model | prompt | before | after | speed-up | each pair | busy CPUs |
|---|---:|---:|---:|---:|---|---|
| phi3-mini | 512 | 4.117 s | 3.995 s | 1.03x | 1.045, 1.033, 1.032, 1.006, 1.044, 1.026, 1.013, 1.023, 1.017, 1.030 | 10.26 -> 10.57 |
| phi3-mini | 3,900 | 37.016 s | 36.892 s | 1.00x | 1.001, 1.007, 1.000, 1.003, 1.010, 1.000, 1.011, 1.002, 1.009, 0.999 | 10.87 -> 10.96 |
| 0.5B | 512 | 0.514 s | 0.504 s | 1.02x | 1.033, 1.009, 1.024, 0.986, 1.038, 1.077, 0.963, 1.039, 1.027, 1.025 | 10.08 -> 10.09 |
| 1.5B | 512 | 1.484 s | 1.497 s | 0.99x | 0.971, 0.988, 0.994, 1.017, 1.006, 0.962, 1.017, 0.970, 1.003, 0.988 | 10.78 -> 10.76 |

31 of 40 pairs faster; 10 of 10 in the cell the rule is decided on. The two Qwen cells scatter by 3 to 4% either way between
processes and have no K/V write worth moving (0.2% of the 1.5B's prefill at 512): they are the no-regression check, and read as
no change.

### What the profile read after the change

Phi-3-mini at 512 tokens, the Ryzen at 12 threads, three passes of the instrumented binary (`amd64/phi3-mini-512-opcpu.txt` before,
`amd64/phi3-mini-512-fix-opcpu.txt` after), ms per prompt token:

| | before | after |
|---|---:|---:|
| attention, wall | 0.685 | 0.428 |
| attention, goroutines running on average | 6.75 | 10.79 |
| the K/V write, wall | 0.285 | 0.057 |
| the K/V write, goroutines running | 1.0 | 10.4 |
| attention, share of wall with one goroutine running | 43% | |

The unit hand-out (0.335 -> 0.308) and the kv-head gathers (0.064 -> 0.061) did not move. The write is still 0.057 ms per token
(0.7% of the prefill), about a fifth of what it was, in the part of it that is not fanned out: the per-row copy is memory-bound
from fresh pages, and the fan-out is the activation fan-out's workers.

On the other machines (profile only): the Intel Core i5-8257U at 8 threads, Phi-3-mini at 512, the write 0.54 -> 0.12 ms per
token and attention 2.55 -> 1.60 (5.65 -> 7.40 goroutines running); the Apple M1 Pro at 3,900 tokens, the write 0.056 -> 0.020.
On the M1 Pro at 512 tokens the write is 0.061 of attention's 0.678 ms per token (9%); no timed window ran there, so the
arm64 gain at 512 is a profile reading (about 0.8% of a prefill at most) and not a graded cell.

### At 3,900 tokens

The effect does not carry: at 3,900 tokens the write is 0.059 ms per token of attention's 2.2 on the Ryzen (1.3% of the prefill,
6% of attention's wall with one goroutine running, 11.1 goroutines running in attention on average), because the write grows with
the prompt and attention with its square. Phi-3-mini's attention is already balanced there; PF8c's unit hand-out is the whole
of its tail.

## What was not checked

- No timed window on arm64 or on the Intel laptop; the M1 Pro and the i5 readings are profiles and hashes.
- Quantised KV (int8) and ring layers go through the old per-row path and were not changed or timed.
- The f16 KV path of `Cache.AppendRows` is held to the per-row path by `TestCache_appendRowsMatchesAppend` and is not part of
  any real-checkpoint hash here (the hashes run the default f32 cache).
