# PF8d: what a CPU prefill spends outside attention, and the row operations fanned out

<!-- citations-at: 3bc142bfd -->

**Status: merged as goinfer #1688 by the maintainer on 2026-12-09 at 20:10 PST, before the laptop's window ran (20:21 to
21:21 PST). On the amd64 machine arm F holds all four conditions (20 of 20 pairs, 1.032× to 1.076× a cell).**

**On arm64 the merged change does not meet its rule.** The laptop's window read 14 of 20 pairs faster, and one cell,
the 1.5B at 3,900 tokens, read 0.830× (slower in 4 of 4 pairs). By the rule's table that is "it does not ship as it
is". The four 512-token and 0.5B cells read 1.020× to 1.069×. A recheck of the slow cell after the window did not
reproduce it (base and new within 3% either way); see "The laptop" below. The rule was written and pushed before
either window and is unchanged.

## What was priced first

After PF8c, attention is 5% to 44% of a CPU prefill and the rest is the feed-forward blocks, the projections and the
row operations around them. This audit asks whether that rest is held back by how the work is handed out, or by the
kernels.

**Instrument.** The decoder test binary at `2be2205f9` with a trace region around each operation of the batched walk
(`instrument.patch.txt`), run under Go's execution tracer by `prof.sh`; `ops_regions.py` reads, per operation, its wall
time, the mean number of goroutines running inside it, and how much of its wall time passed with 1, 2 to 3, 4 to 11 or
12 and more running. The tracer costs up to 9% of a pass; a plain run of the same binary is beside each traced one.
These are pricing readings (one process a cell, no A B B A), taken under the timing lock and the void rule's start
gate. They rank candidates and decide nothing.

**Ryzen 9 5900XT, `GOMAXPROCS=12`.** Share of a prefill's wall time, and goroutines running inside the operation:

| operation | 0.5B @512 | 1.5B @512 | Phi-3-mini @512 | 0.5B @3,900 | 1.5B @3,900 |
|---|---|---|---|---|---|
| feed-forward | 70.5%, 10.1 | 76.4%, 10.7 | 56.7%, 10.7 | 48.7%, 10.5 | 64.8%, 10.9 |
| … its gate and up matmuls | 44.4%, 10.7 | 47.0%, 11.1 | 34.4%, 10.9 | 29.5%, 11.0 | 39.0%, 11.2 |
| … its down matmul | 21.3%, 10.1 | 26.2%, 10.8 | 21.1%, 10.6 | 16.1%, 10.3 | 23.0%, 11.0 |
| … its activation | 4.6%, 5.3 | 3.1%, 5.6 | 1.2%, 5.4 | 2.9%, 5.6 | 2.6%, 5.5 |
| attention | 8.9%, 10.8 | 4.9%, 10.2 | 8.0%, 6.9 | 36.7%, 11.6 | 20.7%, 11.3 |
| q/k/v projections | 7.5%, 8.1 | 7.7%, 9.2 | 24.1%, 10.2 | 5.5%, 8.6 | 6.2%, 9.5 |
| o projection | 4.4%, 9.6 | 4.7%, 10.0 | 6.7%, 10.2 | 3.3%, 9.8 | 3.7%, 10.8 |
| RoPE | 3.4%, 1.0 | 2.6%, 1.0 | 1.9%, 1.0 | 2.6%, 1.0 | 2.2%, 1.0 |
| norm | 2.7%, 1.0 | 2.0%, 1.0 | 1.6%, 1.0 | 2.0%, 1.0 | 1.5%, 1.0 |
| residual add | 1.5%, 1.0 | 1.1%, 1.0 | 0.9%, 1.0 | 1.0%, 1.0 | 0.8%, 1.0 |

**Apple M1 Pro.** The same binary with a wall-clock and process-CPU-time counter around each operation
(`opcpu.py`), read while other work held about one core, so the busy counts read low and only the shares are used:
RoPE, norm and the residual add ran on one goroutine and together were 5.0% (0.5B @512), 3.4% (1.5B @512), 3.2%
(Phi-3-mini @512), 3.7% (0.5B @3,900) and 2.8% (1.5B @3,900) of a prefill's wall time.

**Reading.**

- *The matmuls are kernel-bound.* 10.1 to 11.2 of 12 goroutines run inside them, and 83% to 97% of their CPU samples
  are in the tile kernels (`dotW4A8Tile4RowW16AVX2`; `q4kTile4AVX2`, `q5kTile4AVX2` and `q6kTile4AVX2` on Phi-3-mini).
  What idles there is the start and the end of each fork/join: 2% to 6% of a matmul's wall time has one goroutine
  running and 3% to 9% has two or three.
- *RoPE, norm and the residual add are serial sections:* one loop over the rows on the walker's goroutine, 4.4% to
  7.6% of a prefill here with 11 CPUs idle. The projections' bias add is a fourth (most of the 18% of the 0.5B's q/k/v
  projection time that has one goroutine running).
- *The activation runs on 6 workers of 12*, the cap it has on every architecture.
- Out of this audit's scope: Phi-3-mini's attention has one goroutine running for 43% of its wall time at 512 tokens.

**Candidates, by price** (the share of a prefill they could at most return on the Ryzen at 12 threads):

| candidate | bound | kill criterion | here |
|---|---|---|---|
| fan the row operations out over the activation's workers | 3.9% to 7.0% | fewer than 18 of 20 pairs faster, or a hash differs | built: arm F |
| the activation and row fan-out at up to 16 workers off arm64 (PF8a's cap) | 0.6% to 2.3%, and up to 0.6% more of the rows | the same, against arm F | built: arm G. A worker cap, so the maintainer's to take |
| gate and up in one fork/join in the batched walk | at most half of the gate and up fork/join ramp, 1.2% to 2.4% | — | not built: proposal |
| vector kernels for RMSNorm and RoPE | under the first candidate's bound once the rows are fanned out | — | not built: proposal |

## Rule, written before the run

**The decisions.**

1. **Arm F:** whether CPU prefill takes commit `3bc142bfd` (`parallelRows`: the batched walk's norm, projection bias,
   q/k norm, RoPE, residual add and head norm handed out by rows to the activation fan-out's workers), against
   `2be2205f9`.
2. **Arm G:** whether, on amd64, it also takes the activation and row fan-out at `GOMAXPROCS` up to 16 workers in
   place of 6, against arm F. G is the code commit of the branch `pf-ffn-actcap`, one commit on top of F; `cap.md` on
   that branch names it and carries this rule for it. G changes a worker cap: whatever it reads, it is opened for the
   maintainer and not merged by this record's rule. On arm64 G is F's code with the same cap, so the laptop runs no G
   arm.

Both are meant to change no output, so each is held to the repository's four-condition rule for a bit-identical speed
change. F must hold it on both machines; G on the amd64 machine.

1. **Same bits.** PF8c's `hash.sh` gives the same FNV-64a hash of the last-row prefill logits from the old build and
   the new one for every model, prompt and depth it runs: on the amd64 machine at `GOMAXPROCS` 12 and 32, on the laptop
   at its default. The fixture tests carry the rest: `TestWalkBatch_rowFanoutBitIdentical`,
   `TestParallelRows_coversEachRowOnce`, `TestParallelElementwise_prefillThreshold`.
2. **Memory not higher.** Peak process memory of a one-prompt process at 3,900 tokens (no warm-up, one generation;
   three processes an arm for each Qwen model, on Linux with transparent huge pages as the system has them and again
   with them off): the new build's median is not above the old build's by more than 1% in any group. The fan-out holds no
   buffer. Each fanned-out call allocates its closures and wakes goroutines, so Go bytes allocated in a timed prefill are
   expected to rise by some hundreds of bytes a call, on the order of 100 KiB a prefill; that count is reported and is not
   a condition.
3. **Faster on at least 9 of 10 timed pairs:** at least 18 of the 20 matched pairs on each machine.
4. **It replaces code.** The row loops are replaced by the one helper, whose serial case is the old loop; no switch
   selects the old form beyond `ActivationFanoutEnabled`, which already gated the activation's fan-out.

| outcome for an arm | what follows |
|---|---|
| all four hold on every machine the arm is held to | F ships; G is opened for the maintainer with the result |
| a hash differs | it does not ship |
| memory is higher under condition 2 | it does not ship as it is |
| F passes on one machine and has 16 or 17 of 20 pairs, or fewer, on the other, with no cell's median slower by more than 1% there | parked: opened without merging, the maintainer decides |
| 16 or 17 of 20 pairs on a machine, and no cell's median slower | parked: the maintainer decides |
| fewer than 16 of 20 on every machine, or a cell's median slower by more than 1% | it does not ship as it is |

Each cell's median ratio is also reported against the default speed bar (ship at 1.02× or more), which the
four-condition rule overrides for a bit-identical change.

**Design.**

- **Tier:** day. **Testing tier 1:** small real models at prompt lengths where a pass is long enough for the fan-out to
  act. Tier 0 carries the identity.
- **Machines:** an Apple M1 Pro (6 performance and 2 efficiency cores, 16 GB) on AC power; an AMD Ryzen 9 5900XT (16
  cores, 32 threads, 64 GB) with `GOMAXPROCS=12`, its frequency settings as found and printed in the window's header.
  At this machine's default of 32 threads with boost on, the pricing pass read the 0.5B at 512 tokens 7× slower than at
  12 threads and slowing from pass to pass, the clock collapse KS9 and KS10 record; no timed cell runs there.
- **Cells:** Qwen2.5-Coder-0.5B at 3,900 and 512 tokens, Qwen2.5-Coder-1.5B at 3,900 and 512, Phi-3-mini at 512; the
  Q4_K_M files (PF8c's `models.sh`).
- **Interleaving:** on the amd64 machine twelve processes a cell, A F G G F A A F G G F A; on the laptop eight,
  A F F A A F F A; in one session a machine under its exclusive timing lock (`window.sh`).
- **Reading:** a process loads the model, warms up, runs one untimed pass at the cell's depth, then three times times
  `Generate(ids[:depth], 1)` to its first token (PF8c's `pfaudit_test.go.txt`). A process's reading is the median of its
  three times. The i-th process of one arm is matched with the i-th of the other: 4 pairs a cell, 20 a machine. A pair is
  one ratio; nothing is pooled across processes (`pairs.py`).
- **Cell validity:** the repository's void rule, through `repotool void-rule` (PF8c's `cell.sh`). A process starts only
  with the 1-minute load average not above half the core count (4.0; 8.0) and the available memory not below its need,
  and is void when system swap grows at all while it runs. On top of the rule: all-CPU busy no more than 10% over 3 s
  (5% on the desktop), AC power and no thermal or performance warning on the laptop, exit 0, and all three readings
  printed. A void process voids its cell, which runs again whole, in the same order, once, after the others; the record
  lists it.
- **Fit check:** needs of 1,000, 2,200 and 4,100 MiB (PF8c's) against 13,098 MiB available on the laptop and 56,662 MiB
  on the desktop, read at registration.
- **Reused readings:** none. The pricing readings above are not timed cells.
- **Instrument:** `go test -c` binaries of the decoder package with the harness file beside its tests, one process a
  reading set: `dec-base.test` at `2be2205f9`, `dec-final.test` at `3bc142bfd`, `dec-cap.test` at arm G's commit.
- **Noise:** the noise registry has no entry for this harness. In the pricing pass one build's first-token times differed
  by up to 5% on the desktop; the expected gains are 3% to 6%, so a pair is a process's median of
  three and not a single time. N is not sized by `power.py`: it is the rule's own 9-of-10 form at 20 pairs a machine.
- **Never-swap:** the void rule's swap term (zero growth of system swap in a cell), sampled by `void-rule watch`.
- **Stopping rule:** fixed N. One window a machine, no early stop, no extension, and no second window because of how
  the first reads. If the laptop cannot start its cells (it is in use: a cell waits up to 10 minutes for the load cap),
  its window is reported as not run and F is parked by the table's fourth row.
- **Ambiguous band:** the parked rows of the table.
- **Cost:** about 60 minutes on the desktop (60 timed processes, the waits for the load cap, then the memory runs) and
  about 75 on the laptop (40 timed processes). Each log opens and closes with its wall-clock time.

## Results

### The amd64 window (Ryzen 9 5900XT, `GOMAXPROCS=12`)

18:40 to 19:15 PST on 2026-12-09, under the exclusive timing lock: 60 timed processes, 60 valid, none void, no cell run
again; the 1-minute load average at a process's start was 1.7 to 8.0. Log: `amd64/window.log`.

**Arm F against the base** (`pairs.py amd64/window.log A F md`; first-token time, each process's median of three):

| cell | base ms | F ms | median ratio | pairs (base / F) | faster | busy CPUs base → F |
|---|---|---|---|---|---|---|
| 0.5B @3,900 | 5809.1 | 5511.6 | 1.054× | 1.073, 1.046, 1.049, 1.059 | 4 of 4 | 10.20 → 10.71 |
| 1.5B @3,900 | 14238.8 | 13731.6 | 1.038× | 1.037, 1.038, 1.024, 1.041 | 4 of 4 | 10.46 → 10.85 |
| 0.5B @512 | 559.8 | 518.4 | 1.076× | 1.154, 1.025, 1.079, 1.072 | 4 of 4 | 9.19 → 9.80 |
| 1.5B @512 | 1617.8 | 1527.1 | 1.053× | 1.050, 1.086, 1.035, 1.056 | 4 of 4 | 9.95 → 10.46 |
| Phi-3-mini @512 | 4360.4 | 4208.1 | 1.032× | 1.030, 1.075, 1.024, 1.034 | 4 of 4 | 9.73 → 10.08 |

**20 of 20 pairs faster.** Every cell is at or above the default speed bar of 1.02× as well.

**Against the rule, arm F on amd64:**

| condition | reading | holds |
|---|---|---|
| same bits | `hash.sh`: 24 of 24 hashes identical in the base and the F build (three models, two prompts, two depths; `GOMAXPROCS` 12 and 32). `amd64/hash-F.log` | yes |
| memory not higher | the new median against the old, `mem.py amd64/window.log`: 1.0008 and 1.0040 (0.5B, huge pages on and off), 0.9999 and 1.0013 (1.5B). The limit is 1.01 | yes |
| at least 18 of 20 pairs | 20 of 20 | yes |
| replaces code | the row loops are replaced by `parallelRows`; no new switch | yes |

Peak resident memory, one-prompt processes at 3,900 tokens, MiB:

| group | arm | peaks | median | against base |
|---|---|---|---|---|
| 0.5B, huge pages on | base | 736.4, 736.3, 739.0 | 736.4 | |
| | F | 736.8, 738.8, 737.0 | 737.0 | 1.0008 |
| 0.5B, huge pages off | base | 708.3, 710.1, 708.7 | 708.7 | |
| | F | 711.5, 713.5, 710.8 | 711.5 | 1.0040 |
| 1.5B, huge pages on | base | 1651.3, 1654.7, 1655.0 | 1654.7 | |
| | F | 1650.1, 1654.6, 1655.4 | 1654.6 | 0.9999 |
| 1.5B, huge pages off | base | 1638.5, 1637.4, 1637.1 | 1637.4 | |
| | F | 1639.6, 1639.6, 1640.1 | 1639.6 | 1.0013 |

Go's own counters in the timed prefills (reported, not a condition): the bytes allocated in a prefill did not move by
more than 0.1 MiB in any cell; the count of allocations rose by 7% to 16% (0.5B @3,900: 16,518 → 19,143; Phi-3-mini
@512: 20,836 → 22,288), the closures and goroutine starts of the fanned-out calls.

### The laptop (Apple M1 Pro)

The laptop was on battery until about 19:57 PST, so its window ran after the amd64 one, and after the change had been
merged: 20:21 to 21:21 PST on AC power, under the exclusive timing lock, arms `A1 F1 F2 A2 A3 F3 F4 A4`. 40 timed
processes, 40 valid by the void rule, none void, no cell run again; the 1-minute load average at a process's start was
2.4 to 4.0 (the cap is 4.0) and a process waited up to 271 s for the idle gate. Log: `arm64/window.log`.

`pairs.py arm64/window.log A F md`:

| cell | base ms | F ms | median ratio | pairs (base / F) | faster | busy CPUs base → F |
|---|---|---|---|---|---|---|
| 0.5B @3,900 | 6563.9 | 6449.7 | 1.020× | 0.374, 1.011, 1.047, 1.029 | 3 of 4 | 5.84 → 5.48 |
| **1.5B @3,900** | 21830.6 | 25797.2 | **0.830×** | 0.835, 0.668, 0.908, 0.824 | **0 of 4** | 6.47 → 6.05 |
| 0.5B @512 | 581.8 | 564.7 | 1.069× | 1.074, 0.988, 1.076, 1.063 | 3 of 4 | 6.04 → 6.45 |
| 1.5B @512 | 1568.5 | 1535.1 | 1.043× | 1.240, 1.001, 1.044, 1.042 | 4 of 4 | 6.21 → 6.67 |
| Phi-3-mini @512 | 3854.2 | 3763.3 | 1.023× | 1.022, 1.014, 1.029, 1.023 | 4 of 4 | 6.21 → 6.52 |

**14 of 20 pairs faster. The bar is 18.**

| condition | reading on arm64 | holds |
|---|---|---|
| same bits | `hash.sh` at the default `GOMAXPROCS` of 8: 12 of 12 hashes identical (`arm64/hash-F.log`, read earlier the same day) | yes |
| memory not higher | peak memory footprint at 3,900 tokens, new median against old: 0.9950 (0.5B: 703.7 → 700.2 MiB), 1.0008 (1.5B: 1629.8 → 1631.1 MiB) | yes |
| at least 18 of 20 pairs | 14 of 20; one cell's median slower by 17% | **no** |
| replaces code | as on amd64 | yes |

**What the slow cell's readings look like.** In the 1.5B at 3,900 tokens the base build's own time moved inside the
cell: its four processes read 16.6, 21.5, 22.5 and 22.1 s, and the CPU time of one pass rose from 108 to about 143 s for
the same work. The F processes between them read 19.8, 32.3 (its last pass with 3.2 CPUs busy), 24.8 and 26.8 s, at up
to 169 s of CPU a pass. The last four processes, A F F A, are 22.5, 24.8, 26.8, 22.1 s: F slower by 10% and 21% between
two base readings that agree. In the 0.5B at 3,900 tokens one F process read two of its three passes at 18 s with 2.3
CPUs busy (the 0.374 pair). The void rule passed every one of these: system swap did not grow and each start gate was
met. What slowed the machine in that half hour is not known.

**Recheck of that cell, after the window** (not a timed cell under the rule, which allows one window a machine and no
second because of how the first reads; it changes no outcome). 21:25 to 21:31 PST, exclusive timing lock, the
instrumented builds of the same two commits, four processes base, F, F, base, two passes each
(`arm64/recheck-1.5B-3900`):

| process | first-token ms | CPU s a pass | RoPE + norm + residual, ms a token | feed-forward, ms a token |
|---|---|---|---|---|
| base | 16913, 16511 | 104.3, 105.2 | 0.165 | 2.588 |
| F | 16922, 16651 | 106.4, 106.2 | 0.040 | 2.716 |
| F | 16947, 17055 | 103.3, 102.5 | 0.037 | 2.791 |
| base | 17420, 17498 | 102.3, 102.3 | 0.164 | 2.772 |

Here the machine is in the state of the cell's first base process (16.6 s), the two builds are within 3% of each other
either way, and the row operations themselves are 4× faster in the F build. The slowdown of the window is not
reproduced; nor is a gain shown on this cell, where the row operations are 3.9% of a pass and the feed-forward time
moves by 5% between processes of one build.

Read there earlier the same day, on battery, none of it a timed cell:

- **Same bits:** `hash.sh` at the default `GOMAXPROCS` of 8: 12 of 12 hashes identical in the base and the F build
  (`arm64/hash-F.log`).
- **Per-operation readings** (`opcpu.py`, one process a cell, on battery, the base and the F build minutes apart and not
  interleaved; `arm64/opcpu-base`, `arm64/opcpu-rows`). Wall ms a token, and the process's CPU time over the operation's
  wall time:

| operation | 0.5B @512 | 1.5B @512 | Phi-3-mini @512 | 0.5B @3,900 | 1.5B @3,900 |
|---|---|---|---|---|---|
| feed-forward, base | 0.714, 6.7 | 2.340, 7.1 | 4.598, 6.9 | 0.758, 6.5 | 2.806, 6.3 |
| … its gate and up matmuls | 0.440, 7.0 | 1.498, 7.2 | 3.124, 7.0 | 0.458, 6.7 | 1.708, 6.5 |
| … its down matmul | 0.225, 6.5 | 0.753, 6.9 | 1.383, 6.7 | 0.254, 6.3 | 0.995, 6.2 |
| … its activation | 0.045, 4.9 | 0.083, 5.5 | 0.091, 5.3 | 0.044, 5.0 | 0.099, 4.9 |
| attention, base | 0.113, 5.5 | 0.179, 5.4 | 0.582, 4.8 | 0.776, 5.3 | 1.234, 5.4 |
| q/k/v projections, base | 0.082, 4.5 | 0.228, 5.5 | 1.175, 7.0 | 0.075, 4.9 | 0.236, 5.5 |
| o projection, base | 0.048, 6.0 | 0.139, 6.7 | 0.570, 6.9 | 0.047, 6.1 | 0.153, 6.3 |
| RoPE, base → F | 0.027, 1.0 → 0.007, 4.1 | 0.054, 1.0 → 0.014, 4.4 | 0.110, 1.0 → 0.025, 4.8 | 0.028, 1.0 → 0.006, 4.9 | 0.058, 1.0 → 0.013, 5.1 |
| norm, base → F | 0.030, 1.0 → 0.011, 3.6 | 0.066, 1.0 → 0.019, 4.0 | 0.143, 1.0 → 0.035, 4.6 | 0.030, 1.0 → 0.007, 4.6 | 0.073, 1.0 → 0.018, 4.6 |
| residual add, base → F | 0.024, 1.0 → 0.008, 2.9 | 0.039, 1.0 → 0.013, 3.4 | 0.082, 1.0 → 0.023, 4.1 | 0.017, 1.0 → 0.005, 4.2 | 0.035, 1.0 → 0.010, 4.2 |
| whole prefill, base → F | 1.047 → 0.971 | 3.058 → 2.921 | 7.361 → 6.944 | 1.734 → 1.532 | 4.598 → 4.490 |

  The three row operations fall from 0.081 to 0.026 ms a token on the 0.5B at 512 tokens and from 0.335 to 0.083 on
  Phi-3-mini. The whole-prefill line is two processes minutes apart on a machine in use and decides nothing.

### Outcome

The change was merged by the maintainer (goinfer #1688, 2026-12-09 20:10 PST) before the laptop's window ran, on the
amd64 result. What the rule's table gives with both windows in:

- **amd64:** all four conditions hold.
- **arm64:** same bits and memory hold; 14 of 20 pairs, and one cell's median slower by more than 1%. That is the
  table's last row: **"it does not ship as it is."** The second-to-last clause ("fewer than 16 of 20 on every machine")
  is not met, since amd64 passes; the slower cell alone gives the row.

So by its own rule the merged change is not shown to be a gain on arm64, and its registered window read one cell 17%
slower. The recheck above points at the machine's state in that cell and not at the fan-out, but a recheck is not the
registered instrument. What would settle it under the rule is a new registration for arm64 (a second window is not
allowed by this one), on a machine not in use; until then the maintainer has the choice of leaving the merge as it is
or turning the row fan-out off on arm64 (`RowFanoutMinElems` and `parallelRows` have no architecture switch today).

A registered confirmation of the slow cell (`confirm.md`, run after this record's window) was not steady (the base
arm's readings spanned 1.402×), so it decides nothing; all six of its pairs read the new build faster.

Arm G's result is in `cap.md` (merged as goinfer #1689 with the maintainer's approval; it changes nothing on arm64).

## What is structural and what is kernel-bound

- **Structural, and fixed by arm F:** RoPE, the norms, the residual adds and the projections' bias adds ran one row
  after another on one goroutine: 4.4% to 7.6% of a prefill on the 5900XT at 12 threads, 2.8% to 5.0% on the M1 Pro.
- **Structural, a worker cap, the maintainer's (arm G):** the activation and now the row operations stop at 6 workers
  on a machine timed at 12 threads.
- **Not structural:** the matmuls. The feed-forward blocks and the projections are 57% to 89% of a prefill on the
  5900XT. 10 to 11 of 12 goroutines run inside them there and 6 to 7 of 8 CPUs on the M1 Pro, 83% to 97% of their CPU samples are in the tile kernels, and
  the activation quantizer ahead of them is 0.3% of a prefill or less. System CPU time is 0.5% of the process's or
  less and a prefill makes under 25,000 allocations, so neither the allocator nor the collector is a factor. What
  idles in a matmul is the start and the end of each fork/join (5% to 15% of its wall time with three or fewer
  goroutines running); a standing worker pool for that is recorded as lost twice in aikit's `perf-dead-ends.md` (8.1,
  8.1b).

## Proposals, not built

Prices are the share of a prefill each could at most return on the 5900XT at 12 threads.

| | proposal | price | why it was not built |
|---|---|---|---|
| 1 | an int4 prefill tile on amd64 that multiplies the raw nibbles with `VPMADDUBSW` and corrects by 8 times the activation sum, in place of two sign extensions and two `VPMADDWD` a 32-element group | at most about 15%, counted on paper and not measured: about 2 of 9 instructions a group in a kernel that is about 80% of a 512-token prefill | aikit assembly over several days; the integer part is exact, so it can be bit-identical, and it needs the full kernel gate |
| 2 | gate and up, and q, k and v, each in one fork/join in the batched walk | 1.2% to 2.4% and 1.3% to 1.8% | needs an aikit entry point that runs the prefill tile over several weight matrices in one fan-out; the existing batch entry uses the per-row kernels and would lose the tile |
| 3 | the activation folded into the gate and up fan-out's workers | 0.6% to 2.3%, the same price as arm G | arm G buys it with a constant |
| 4 | RMSNorm vectorised with the same four f64 lanes, and one RoPE angle table a pass shared by q and k | under 1% once the rows are fanned out | small; scalar Go today, and the trig calls are about half of RoPE |
| 5 | on arm64, screening `GOINFER_W4A8_BATCH=1` and `GOINFER_CPU_FUSED_GATEUP=1` at prefill depths | unknown, expected small: the fused gate and up path declines the row-repacked weights | a default; not timed |

Anything that changes numerics (folding integer sums across lanes, a different group structure) is outside this
audit.

## Not verified

- Whether the row fan-out is slower, equal or faster on the 1.5B at 3,900 tokens on arm64: the window says slower, the
  recheck says equal, and neither was read on an idle machine.
- What slowed the laptop between 20:36 and 21:00 PST.
- Phi-3-mini at 3,900 tokens was not priced or timed.
- The 5900XT's default of 32 threads was not timed (the clock collapse named under Design); the hashes were read there.
- The new tests ran on arm64 and were vetted for amd64; on amd64 they run in CI.

## Files

- `window.sh`, `pairs.py`: the window and its matched pairs. PF8c's `cell.sh`, `hash.sh`, `models.sh`, `mem.py`,
  `rsswatch.py` and harness files are used in place (`../pf8c-prefill-attn-units-2026-12-09`).
- `mem.py`: the memory runs of a window log, three arms.
- `prof.sh`, `ops_regions.py`, `opcpu.py`, `instrument.patch.txt`: the pricing pass.
- `amd64/window.log`, `amd64/hash-F.log`, `amd64/price-base` (the pricing pass's per-operation summaries);
  `arm64/window.log`, `arm64/hash-F.log`, `arm64/opcpu-base`, `arm64/opcpu-rows`, `arm64/recheck-1.5B-3900`; `confirm.md`, `confirm.sh`, `confirm.py`, `arm64/confirm.log`.
