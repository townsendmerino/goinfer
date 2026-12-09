# PF8c: prefill attention in (head, row tile) units, on the faster fused tile

<!-- citations-at: c841c6ced -->

**Status: graded on 2026-12-09. All four conditions of the rule hold on both machines, so under it the change ships. The
rule was committed and pushed before either window started (`d5de50b5b`) and is unchanged; everything from "Result" down
was added after the windows ran.**

**Answer.** Prefill attention was the part holding a long prompt back, in how its work was handed out and in the tile
around the SIMD loops, not in the loops. With the work handed out in (query head, row tile) units and aikit's faster
fused tile, the first token after a 3,900-token prompt comes 1.54× as fast on Qwen2.5-Coder-0.5B on an Apple M1 Pro
(9.49 → 6.17 s) and 1.47× on a Ryzen 9 5900XT at 12 threads (8.33 → 5.69 s). The 1.5B gains 1.16× and 1.08× there, and
at 512 tokens the three models gain 1.05× to 1.25×. All 40 matched pairs are faster, every hash is the same, and each
prefill allocates less. One memory reading goes the other way and is set out under "Memory".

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

## Result

| condition | Apple M1 Pro | Ryzen 9 5900XT, `GOMAXPROCS=12` |
|---|---|---|
| 1. same bits | 12 of 12 hashes | 24 of 24 hashes, at `GOMAXPROCS` 12 and 32 |
| 2. memory: bytes allocated in a timed prefill | lower in all 5 cells | lower in all 5 cells |
| 2. memory: one-prompt process, new median over old | 0.982 and 0.985 | 0.993 and 0.968 with huge pages, 0.976 and 0.965 without |
| 3. faster pairs | 20 of 20 | 20 of 20 |
| 4. replaces code | yes | yes |

Every cell's median ratio is also at or above the default 1.02× bar; the lowest is 1.05× on each machine. All four
conditions hold on both machines: the first row of the outcome table.

### What was holding prefill back

Three things in the attention of a prompt of 512 tokens or more (the f32 path, `kvAttend.f32Heads`), none of them in the
inner SIMD loops:

1. **Idle workers.** Each worker took a fixed run of ⌈heads ÷ workers⌉ query heads. The 0.5B has 14 heads, so 6 workers
   took 3, 3, 3, 3 and 2, five busy and one idle, and 12 workers took 2 each on seven. Only a pool with more workers than
   heads handed work out in smaller pieces. The "busy CPUs" column below shows it: 5.2 of 6 on the laptop and 8.0 of 12
   on the desktop for the 0.5B at 3,900 tokens, before.
2. **Keys the mask throws away.** The fused tile computed every 512-key block whole for the whole row tile, including
   the keys a causal row cannot see, in a score block of the caller's row tile: about 1 MiB a worker, past the cache
   that the 512-key block was chosen to fit.
3. **arm64 glue in Go.** The matmul's 2×8 column-group epilogue and the two softmax passes around the exponent ran as
   scalar Go loops, and every serial matmul call allocated a closure.

### What changed

- **aikit** (`v2.1.1-0.20261209074132-4305f635f55a`, its pull requests 130 and 131): `attn.AttendTileFused` folds 32 rows
  at a time into a scratch of fixed size, cuts a key block at the last key its rows can see when that drops 64 keys or
  more (`attn.FusedAttnTrimMin`, through `FusedAttnScratch.VPart`), and has NEON kernels for the epilogue and the
  softmax passes. amd64 gets the fold and the trim; it has no assembly for those passes.
- **goinfer** (`c841c6ced`): `kvAttend.f32Heads` cuts a sweep into (query head, row tile) units, about 16 a worker, that
  the workers claim one at a time, the last row tile first. A wave gathers each kv head once into a leading pool slot
  and every worker reads it there, so a model with more kv heads than workers balances the same way. It replaces both
  earlier arms. A slot takes the kernel's own scratch where that is no larger than what it replaces
  (`fusedSlotTrims`), and only as many slots as the model has kv heads hold gather buffers (`newHeadWorkerPoolK`).

### Times

Seconds to the first token, the median of an arm's four readings; a pair's ratio is old over new. Busy CPUs is the
process's CPU time over its wall time, in a reading.

Apple M1 Pro (`arm64/window.log`):

| model | prompt | before | after | speed-up | each pair | busy CPUs |
|---|---:|---:|---:|---:|---|---|
| 0.5B | 3,900 | 9.487 s | 6.168 s | 1.54× | 1.534, 1.537, 1.523, 1.560 | 5.22 → 6.11 |
| 1.5B | 3,900 | 18.984 s | 16.363 s | 1.16× | 1.163, 1.124, 1.157, 1.196 | 6.42 → 6.48 |
| 0.5B | 512 | 0.608 s | 0.519 s | 1.17× | 1.171, 1.173, 1.160, 1.172 | 5.76 → 6.05 |
| 1.5B | 512 | 1.645 s | 1.560 s | 1.05× | 1.054, 1.056, 1.056, 1.056 | 6.55 → 6.57 |
| phi3-mini | 512 | 3.983 s | 3.733 s | 1.07× | 1.086, 1.073, 1.062, 1.065 | 6.42 → 6.52 |

20 of 20 pairs faster.

Ryzen 9 5900XT, `GOMAXPROCS=12` (`amd64/window.log`):

| model | prompt | before | after | speed-up | each pair | busy CPUs |
|---|---:|---:|---:|---:|---|---|
| 0.5B | 3,900 | 8.334 s | 5.685 s | 1.47× | 1.474, 1.455, 1.457, 1.459 | 7.97 → 10.21 |
| 1.5B | 3,900 | 15.114 s | 14.050 s | 1.08× | 1.091, 1.072, 1.068, 1.079 | 10.45 → 10.44 |
| 0.5B | 512 | 0.691 s | 0.554 s | 1.25× | 1.278, 1.327, 1.201, 1.205 | 8.28 → 9.17 |
| 1.5B | 512 | 1.714 s | 1.583 s | 1.08× | 1.077, 1.089, 1.097, 1.038 | 9.88 → 9.97 |
| phi3-mini | 512 | 4.496 s | 4.303 s | 1.05× | 1.060, 1.042, 1.048, 1.027 | 9.66 → 9.81 |

20 of 20 pairs faster.

### Which part does what

Arm K is the old goinfer code on the new aikit, so A against K is aikit's kernels alone and K against F is goinfer's
change on top of them (`parts.py`). It decides nothing.

Apple M1 Pro:

| model | prompt | aikit's kernels alone | goinfer's change on top | both |
|---|---:|---:|---:|---:|
| 0.5B | 3,900 | 1.33× | 1.16× | 1.54× |
| 1.5B | 3,900 | 1.15× | 1.00× | 1.16× |
| 0.5B | 512 | 1.07× | 1.10× | 1.17× |
| 1.5B | 512 | 1.03× | 1.03× | 1.05× |
| phi3-mini | 512 | 1.03× | 1.04× | 1.07× |
| pairs faster | | 20 of 20 | 18 of 20 | 20 of 20 |

Ryzen 9 5900XT:

| model | prompt | aikit's kernels alone | goinfer's change on top | both |
|---|---:|---:|---:|---:|
| 0.5B | 3,900 | 1.12× | 1.31× | 1.47× |
| 1.5B | 3,900 | 1.05× | 1.03× | 1.08× |
| 0.5B | 512 | 1.02× | 1.22× | 1.25× |
| 1.5B | 512 | 1.01× | 1.07× | 1.08× |
| phi3-mini | 512 | 1.00× | 1.04× | 1.05× |
| pairs faster | | 14 of 20 | 20 of 20 | 20 of 20 |

The two machines split the gain differently. On arm64 the kernels carry most of it at 3,900 tokens: the NEON passes are
arm64 only. On the desktop the hand-out carries most of it: with 12 workers the fixed runs left five idle on the 0.5B,
and amd64 has only the fold and the trim. The 1.5B at 3,900 tokens gains
nothing from the hand-out on the laptop (12 heads divide evenly over 6 workers) and its two slower K-to-F pairs are
there (0.986 and 0.985). aikit alone is not a reliable gain on the desktop at 512 tokens (14 of 20 pairs), which is why
the two parts are gated together.

### Where the time goes now

Counted milliseconds per token of the last timed reading, the mean of an arm's two processes, old → new (`ops.py`):

Apple M1 Pro:

| model | prompt | attention (ms/token) | feed-forward (ms/token) | the rest (ms/token) | attention's share |
|---|---:|---|---|---|---|
| 0.5B | 3,900 | 1.542 → 0.688 | 0.699 → 0.693 | 0.191 → 0.190 | 63% → 44% |
| 1.5B | 3,900 | 1.810 → 1.117 | 2.530 → 2.548 | 0.536 → 0.542 | 37% → 27% |
| 0.5B | 512 | 0.283 → 0.106 | 0.692 → 0.693 | 0.201 → 0.204 | 24% → 11% |
| 1.5B | 512 | 0.343 → 0.176 | 2.322 → 2.320 | 0.524 → 0.523 | 11% → 6% |
| phi3-mini | 512 | 1.016 → 0.540 | 4.616 → 4.632 | 2.018 → 2.011 | 13% → 8% |

Ryzen 9 5900XT:

| model | prompt | attention (ms/token) | feed-forward (ms/token) | the rest (ms/token) | attention's share |
|---|---:|---|---|---|---|
| 0.5B | 3,900 | 1.140 → 0.541 | 0.768 → 0.710 | 0.222 → 0.209 | 54% → 37% |
| 1.5B | 3,900 | 1.023 → 0.750 | 2.321 → 2.325 | 0.529 → 0.525 | 26% → 21% |
| 0.5B | 512 | 0.295 → 0.097 | 0.799 → 0.736 | 0.250 → 0.231 | 22% → 9% |
| 1.5B | 512 | 0.295 → 0.152 | 2.409 → 2.361 | 0.581 → 0.577 | 9% → 5% |
| phi3-mini | 512 | 0.984 → 0.671 | 4.820 → 4.837 | 2.951 → 2.958 | 11% → 8% |

Attention is no longer the largest part of any cell. What is left of a prefill is mostly the feed-forward blocks, whose
code this change does not touch. The desktop's 0.5B feed-forward figures still fall by 6 to 8%, and arm K places that
with goinfer's change, not aikit's (0.755 → 0.710 and 0.803 → 0.736 from K to F); the cause was not isolated.

### Memory

**One-prompt process at 3,900 tokens**, the registered measure: peak memory of each of three processes an arm, in MiB,
and the ratio of the medians (`mem.py`). The laptop's figure is the peak memory footprint, the desktop's the peak
resident set.

| machine | model | old | new | new over old |
|---|---|---|---|---:|
| M1 Pro | 0.5B | 714.5 / 714.1 / 715.5 | 702.0 / 699.9 / 701.4 | 0.982 |
| M1 Pro | 1.5B | 1,654.7 / 1,655.2 / 1,657.4 | 1,631.4 / 1,631.1 / 1,630.2 | 0.985 |
| 5900XT, huge pages on | 0.5B | 733.5 / 735.4 / 735.8 | 730.4 / 731.0 / 730.2 | 0.993 |
| 5900XT, huge pages off | 0.5B | 727.1 / 726.8 / 726.5 | 712.0 / 708.2 / 709.2 | 0.976 |
| 5900XT, huge pages on | 1.5B | 1,703.7 / 1,702.6 / 1,703.7 | 1,648.5 / 1,649.6 / 1,650.0 | 0.968 |
| 5900XT, huge pages off | 1.5B | 1,698.2 / 1,697.4 / 1,697.9 | 1,637.6 / 1,638.5 / 1,638.6 | 0.965 |

**The timed processes** (warm-up, then three generations at depth), old → new. The harness's MB are 2^20 bytes:

Apple M1 Pro:

| model | prompt | peak memory of each process (MiB) | allocated per prefill (MB) | mallocs per prefill |
|---|---:|---|---|---|
| 0.5B | 3,900 | 958 / 959 → 933 / 931 | 250.7 to 251.2 → 233.3 to 233.8 | 37,795 to 37,846 → 9,997 to 10,056 |
| 1.5B | 3,900 | 2,146 / 2,146 → 2,098 / 2,101 | 494.6 to 496.5 → 469.9 to 470.5 | 43,445 to 43,491 → 15,648 to 15,681 |
| 0.5B | 512 | 608 / 608 → 598 / 607 | 57.9 → 50.5 | 6,464 to 6,472 → 6,014 to 6,027 |
| 1.5B | 512 | 1,405 / 1,405 → 1,384 / 1,384 | 105.3 to 105.4 → 96.3 to 96.5 | 8,469 to 8,501 → 7,995 to 8,033 |
| phi3-mini | 512 | 4,053 / 4,052 → 3,954 / 4,031 | 873.6 to 873.7 → 866.9 to 867.0 | 11,572 to 11,605 → 13,755 to 13,785 |

Ryzen 9 5900XT:

| model | prompt | peak memory of each process (MiB) | allocated per prefill (MB) | mallocs per prefill |
|---|---:|---|---|---|
| 0.5B | 3,900 | 902 / 906 → 947 / 950 | 272.4 to 272.5 → 236.8 to 236.9 | 43,953 to 43,974 → 16,489 to 16,536 |
| 1.5B | 3,900 | 2,031 / 2,034 → 1,936 / 1,938 | 530.3 to 530.9 → 474.3 to 475.5 | 47,079 to 47,131 → 19,271 to 19,334 |
| 0.5B | 512 | 630 / 645 → 636 / 620 | 68.7 → 53.5 to 53.7 | 8,900 to 8,910 → 8,640 to 8,679 |
| 1.5B | 512 | 1,450 / 1,450 → 1,415 / 1,417 | 120.6 to 120.7 → 101.6 to 101.7 | 10,487 to 10,522 → 10,000 to 10,068 |
| phi3-mini | 512 | 3,151 / 3,156 → 3,152 / 3,151 | 886.9 → 873.5 to 873.6 | 19,029 to 19,078 → 20,822 to 20,853 |

Bytes allocated per prefill are lower in all ten cells. The count of allocations falls by more than half at 3,900
tokens (the closure a serial matmul call allocated is gone) and rises by about 2,000 on Phi-3-mini, most likely because
its 32 kv heads are gathered in several waves a layer, each its own fan-out; its bytes are lower.

**One reading goes the other way, and it is huge-page rounding.** On the desktop the timed process of the 0.5B at 3,900
tokens peaks 45 MiB higher in resident memory (902 / 906 → 947 / 950 MiB), though its Go heap is smaller: the runtime
holds 1,009 to 1,021 MiB from the OS in the old build and 953 to 957 MiB in the new. This is not the registered
measure, so it was run again after the window, untimed, with transparent huge pages as the system has them and off
(`rssdiag.sh`, `amd64/rssdiag.log`, two processes an arm):

| huge pages | old, peak resident (MiB) | new, peak resident (MiB) | old, in huge pages | new, in huge pages |
|---|---|---|---|---|
| on (`always`) | 906.5 / 910.1 | 949.3 / 948.9 | 822 / 820 | 858 / 856 |
| off for the process | 910.0 / 911.0 | 901.5 / 898.6 | 0 | 0 |

With huge pages off the new build is 9 to 12 MiB lower; with them on it is 39 to 43 MiB higher, and the difference is
in the memory the kernel backs with 2 MiB pages. The engine holds less; the kernel rounds what it holds up to more
whole huge pages. Only this cell shows it: the 1.5B at 3,900 tokens is 95 MiB lower with huge pages on, and the
one-prompt processes above are lower in both modes. A reader who caps resident memory tightly on a machine with huge
pages set to `always` should know the 0.5B's long-prompt peak can sit about 45 MiB higher there.

**By construction.**

- A slot's fused scratch is never larger than before (`TestFusedScratch_neverAboveTheTileSizedShape`). At the timed
  shapes it is 208 KiB at head dim 64, 280 KiB at 96 and 352 KiB at 128, where the buffers it replaces were 1.25 to
  1.58 MiB (a 512- or 537-row tile). Past about 25,000 keys at head dim 64, or 17,700 at 128, the row tile is short
  enough that the old buffers are the smaller: the slot keeps them and the kernel computes its key blocks whole there,
  to the same bits. A sweep of 64 rows or fewer (decode, an image pass) is never trimmed and keeps the old buffers too.
- Gather buffers (K and V of one kv head, `2 × keys × head dim` floats) sat in every slot and are now in as many slots
  as the model has kv heads (`TestHeadWorkerPool_gatherBuffersFollowTheKVHeads`): at 3,900 keys that is 1.9 MiB a slot
  at head dim 64 and 3.8 MiB at 128, in 2 slots instead of 6 or 12 for the Qwen models. Phi-3-mini has a kv head a
  query head, so nothing changes for it. `PrefillAttnWorkersK` still charges them to every slot: an upper bound.

### Same results

`hash.sh` runs the old and the new build on real checkpoints and compares the FNV-64a hash of the last-row prefill
logits: the 0.5B, the 1.5B and Phi-3-mini, at 512 and 3,900 tokens, on two prompts each (a text prompt and one of spread
token ids).

- **Laptop:** 12 of 12 identical (`arm64/hash.log`, 06:58 to 07:04 PST).
- **Desktop:** 24 of 24 identical, the 12 at `GOMAXPROCS=12` and again at 32 (`amd64/hash.log`, 06:57 to 07:11 PST).

The hashes differ between the two machines, as they do for any f32 path; the comparison is old against new on one
machine. On fixtures, `TestF32Heads_unitStealingMatchesSerial` checks the unit hand-out against the serial sweep,
`TestF32Heads_comparisonSeesTheWrongKVSlot` shows that comparison fails when a unit reads another kv head's slot, and
`TestPrefillAttnPoolInvariance` and `TestAttendF32Fanout_bitIdentical` pass unchanged.

### Validity

- **Laptop:** 42 of 42 processes valid (30 timed, 12 memory runs), no void and no re-run. Window 00:11:39 to 00:36:41
  PST under the exclusive timing lock, on AC power. A process waited up to 64 s for the load cap (753 s in all); the
  highest 1-minute load average at a start was 3.99 against the cap of 4.0, the lowest available memory 11,624 MiB, and
  system swap read 472.6 or 464.6 MiB at every start and end, never higher at an end than at its start.
- **Desktop:** 30 of 30 timed processes valid, no void and no re-run. Window 00:12:48 to 00:28:54 PST under the
  exclusive timing lock. The longest wait was 11 s; the highest load average at a start was 7.89 against the cap of 8.0,
  the lowest available memory 59,923 MiB, and system swap read 3,467.5 MiB throughout. Its 24 memory runs go through
  `rsswatch.py`, not `cell.sh`: they ran in the same locked session, one at a time, without the void rule's gate.
- The hash runs and the huge-page check are untimed and held each machine's lock shared.

### Setup

- **Laptop:** Apple M1 Pro, 8 CPUs, 16 GB, macOS 26.7.3, `GOMAXPROCS` unset, so 6 attention workers (`MaxAttnWorkers`).
- **Desktop:** AMD Ryzen 9 5900XT, 32 logical CPUs, 64 GB, Linux 7.3.4, `GOMAXPROCS=12`, so 12 attention workers. As
  found: clock boost on, governor `powersave` under `amd-pstate-epp`, transparent huge pages `always`. Boost was off
  for [`ks12-x86-prefill-attn-cap-2026-12-04`](../ks12-x86-prefill-attn-cap-2026-12-04/README.md), so its seconds are
  not comparable with these.
- **Builds:** go1.27.2, `go test -c -tags goinfer_testhooks` of the decoder package with the two harness files. A is
  `e635cb487`; K is `e635cb487` with the five modules' aikit pin of `c841c6ced`; F is `c841c6ced`. The first 16 hex
  digits of each binary's SHA-256 open its window log.

### What it does not say

- Two machines, and the desktop at `GOMAXPROCS=12` with its clock boost on, as found. Its default `GOMAXPROCS` of 32 was
  not timed; the hash check ran there.
- Prompts under 512 tokens, exact prefill (`ExactPrefill`) and decode do not take this path and are not changed.
- Phi-3-mini at 3,900 tokens was hashed, not timed.
- The worker count (`PrefillAttnWorkersK`) and the x86 cap of 16 were not re-screened. The cap was chosen for how heads
  divide over workers, which this change removes, so the best cap may have moved. That is a default, and it is the
  maintainer's to change.
- amd64 has no assembly for the epilogue and the softmax passes, so its share of the kernel gain is the fold and the
  trim alone.
- No peer comparison was re-measured; `docs/benchmarks.md` is unchanged.

## Files

- `window.sh`, `cell.sh`, `models.sh`: the window and its cells.
- `hash.sh`: the same-bits check on real checkpoints.
- `rsswatch.py`: peak resident memory of a process on Linux, and what it was made of.
- `rssdiag.sh`: the huge-page check of the one memory reading that went the other way, run after the window.
- `pairs.py`, `mem.py`: the tables from a window's log. `parts.py`: the three arms against each other. `ops.py`: the
  per-operation table.
- `arm64/`, `amd64/`: each machine's `window.log` (every gate, reading and memory run), `ops.txt` (the per-operation
  lines of its 30 timed processes) and `hash.log`; `amd64/rssdiag.log`.
- `pfaudit_test.go.txt`, `pfaudit_hash_test.go.txt`: the harness tests, copied beside the decoder package's tests as
  `pfaudit_test.go` and `pfaudit_hash_test.go` to build the three binaries with the `goinfer_testhooks` tag.
