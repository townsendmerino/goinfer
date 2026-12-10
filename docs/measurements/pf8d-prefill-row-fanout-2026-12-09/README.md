# PF8d: what a CPU prefill spends outside attention, and the row operations fanned out

<!-- citations-at: 3bc142bfd -->

**Status: registered on 2026-12-09, before any timed window. Nothing below "Rule" is a result yet.**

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

## Files

- `window.sh`, `pairs.py`: the window and its matched pairs. PF8c's `cell.sh`, `hash.sh`, `models.sh`, `mem.py`,
  `rsswatch.py` and harness files are used in place (`../pf8c-prefill-attn-units-2026-12-09`).
- `prof.sh`, `ops_regions.py`, `opcpu.py`, `instrument.patch.txt`: the pricing pass.
