# PF8c: prefill attention in (head, row tile) units, on the faster fused tile

<!-- citations-at: c841c6ced -->

**Status: registered on 2026-12-09, before the timed window. The results are added below the rule once the window has
run; the rule is not edited after this commit.**

## Rule, written before the run

**The decision.** Whether CPU prefill takes commit `c841c6ced` with aikit `v2.1.1-0.20261209074132-4305f635f55a`
(`kvAttend.f32Heads` handing out (query head, row tile) units, the per-slot fused scratch of `fusedSlotTrims`, the gather
buffers in as many pool slots as the model has kv heads, and aikit's fused tile with its 32-row fold, key-block trim and
arm64 kernels), against `e635cb487` with aikit `v2.1.0`.

It is meant to change no output, so the rule is the repository's four-condition rule for a bit-identical speed change,
on both machines:

1. **Same bits.** `hash.sh` gives the same FNV-64a hash of the last-row prefill logits from the old build and the new
   one for every model, prompt and depth it runs: on the amd64 machine at `GOMAXPROCS` 12 and 32. The fixture tests carry
   the rest: `TestF32Heads_unitStealingMatchesSerial`, `TestPrefillAttnPoolInvariance`, `TestAttendF32Fanout_bitIdentical`.
2. **Memory not higher.**
   - By construction: `TestFusedScratch_neverAboveTheTileSizedShape` (no slot's fused scratch is above the shape it
     replaces) and `TestHeadWorkerPool_gatherBuffersFollowTheKVHeads`.
   - Go bytes allocated in a timed prefill are not higher in any cell.
   - Peak process memory of a one-prompt process at 3,900 tokens (no warm-up, one generation; three processes an arm for
     each Qwen model, on Linux with transparent huge pages as the system has them and again with them off): the new
     build's median is not above the old build's by more than 1% in any group.
3. **Faster on at least 9 of 10 timed pairs:** at least 18 of the 20 matched pairs on each machine.
4. **It replaces code.** The unit hand-out replaces both earlier fan-out arms, and no switch selects the old form.

| outcome | what follows |
|---|---|
| all four hold on both machines | the change ships |
| a hash differs | it does not ship |
| memory is higher under condition 2 | it does not ship as it is |
| 16 or 17 of 20 pairs on a machine, and no cell's median slower | parked: the maintainer decides |
| fewer than 16 of 20, or a cell's median slower by more than 1% | it does not ship as it is |

Each cell's median ratio is also reported against the default speed bar (ship at 1.02× or more), which the four-condition
rule overrides for a bit-identical change.

**Design.**

- **Tier:** day. **Testing tier 1:** small real models at the prompt lengths where the mechanism acts (the f32 attention
  path starts at 512 tokens, and 3,900 tokens is more than one row tile). Tier 0 carries the identity and the memory
  counters above.
- **Machines:** an Apple M1 Pro (6 performance and 2 efficiency cores, 16 GB) on AC power; an AMD Ryzen 9 5900XT (16
  cores, 32 threads, 64 GB) with `GOMAXPROCS=12`, its frequency settings as found and printed in the window's header.
- **Cells:** Qwen2.5-Coder-0.5B at 3,900 and 512 tokens, Qwen2.5-Coder-1.5B at 3,900 and 512, Phi-3-mini at 512; the
  Q4_K_M files (`models.sh`).
- **Interleaving:** six processes a cell, A K F F K A, in one session a machine under its exclusive timing lock
  (`window.sh`). A is `e635cb487`. F is `c841c6ced`. K is A's goinfer code with only the aikit pin moved: it shows which
  part does what, and decides nothing.
- **Reading:** a process loads the model, warms up, runs one untimed pass at the cell's depth, then twice times
  `Generate(ids[:depth], 1)` to its first token (`pfaudit_test.go.txt`). Reading j of A's i-th process is matched with
  reading j of F's i-th process: 4 pairs a cell, 20 a machine. A pair is one ratio; nothing is pooled (`pairs.py`).
- **Cell validity:** the repository's void rule, through `repotool void-rule` (`cell.sh`). A process starts only with the
  1-minute load average not above half the core count (4.0; 8.0) and the available memory not below its need, and is void
  when system swap grows at all while it runs. On top of the rule: all-CPU busy no more than 10% over 3 s (5% on the
  desktop), AC power and no thermal or performance warning on the laptop, exit 0, and both readings printed. A void
  process voids its cell, which runs again whole, in the same order, once, after the others; the record lists it.
- **Fit check:** needs of 1,000, 2,200 and 4,100 MiB (the peak resident memory of the same processes in this work's
  earlier runs, rounded up) against 12,279 MiB available on the laptop and 60,165 MiB on the desktop, read at
  registration.
- **Reused readings:** none. This work's earlier windows started their processes on an idle gate alone, and most started
  above the load cap, carrying the load of the process before them. Under the void rule those are void, so no number is
  taken from them.
- **Instrument:** `go test -c` binaries of the decoder package with the harness file beside its tests, one process a
  reading set. It is the cheapest instrument that compares two builds of the kernel library the engine links; the
  question is a new/old ratio, so there is no server and no peer arm.
- **Noise:** the noise registry has no entry for this harness. N is not sized by `power.py`: it is the rule's own
  9-of-10 form at 20 pairs a machine.
- **Never-swap:** the void rule's swap term (zero growth of system swap in a cell), sampled by `void-rule watch`.
- **Stopping rule:** fixed N. One window a machine, no early stop, no extension, and no second window because of how the
  first reads.
- **Ambiguous band:** the parked row of the table.
- **Cost:** about 30 minutes on the laptop and 25 on the desktop: 30 timed processes, the waits for the load cap, then
  the memory runs. Each log opens and closes with its wall-clock time.

## Files

- `window.sh`, `cell.sh`, `models.sh`: the window and its cells.
- `hash.sh`: the same-bits check on real checkpoints.
- `rsswatch.py`: peak resident memory of a process on Linux, and what it was made of.
- `pairs.py`, `mem.py`: the tables from a window's log.
- `pfaudit_test.go.txt`, `pfaudit_hash_test.go.txt`: the harness tests, copied beside the decoder package's tests as
  `pfaudit_test.go` and `pfaudit_hash_test.go` to build the three binaries with the `goinfer_testhooks` tag.
