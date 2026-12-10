# PF8g: Phi-3-mini's prefill writes its K/V on one goroutine

<!-- citations-at: ff457198a -->

**Status: rule registered 2026-12-09 before any timed run. Results are added below it after the window.**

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
