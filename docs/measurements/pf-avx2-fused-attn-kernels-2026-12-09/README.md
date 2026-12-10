# AVX2 kernels for the fused attention tile: the effect on x86 prefill

<!-- citations-at: 2be2205f9 -->

**Status: graded on 2026-12-09. All four conditions hold and no cell is slower, so under the rule the kernels ship and
the pin moves. The rule was committed and pushed before the window started (`9fc097f72`) and is unchanged; everything
from "Result" down was added after the window ran.**

**Answer.** On x86 the fused attention tile is 1.34× to 1.46× faster with the three kernels (70 of 70 pairs), and the
first token after a 3,900-token prompt comes 1.11× as fast on Qwen2.5-Coder-0.5B (5.70 → 5.14 s) and 1.06× on the 1.5B
(14.13 → 13.38 s) at 12 threads on a Ryzen 9 5900XT, all 20 pairs faster. At 512 tokens nothing measurable changes
(1.00× and 1.01×). Every hash is the same and nothing more is allocated.

A follow-up to [PF8c](../pf8c-prefill-attn-units-2026-12-09/README.md), which left amd64 with no assembly for the fused
tile's matmul epilogue and softmax passes. aikit's branch `pf-fused-avx2` (`34de1b9`, from aikit `653f3bc`) adds them:
`dotFMA3x4Fold`, `fusedScaleMaxAVX2` and `fusedSubAVX2`. Whether those kernels ship is aikit's decision, by the rule in
follow-up 16 of its CPU-acceleration record (under the internal docs of the aikit repository), written there before this
run. This record holds that rule's timed window, and the question that is goinfer's: what moving the aikit pin does to
the time to first token.

## Rule, written before the run

**The decision.** Whether goinfer moves its aikit pin to a commit with the three kernels, with no change to goinfer's
code. The kernels are meant to change no output, so it is the repository's four-condition rule for a bit-identical
speed change, on one machine, an AMD Ryzen 9 5900XT at `GOMAXPROCS=12`:

1. **Same bits.** `hash.sh` of PF8c gives the same FNV-64a hash of the last-row prefill logits from goinfer main built
   against the aikit it pins (`v2.1.1-0.20261209074132-4305f635f55a`) and built against the kernel branch, for every
   model, prompt and depth it runs, at `GOMAXPROCS` 12 and 32. aikit's own hash, one over 2,287 `MatmulBT` shapes and
   one over 384 fused-tile cases, is the same from its old tree and its new one, with AVX2 on and forced off.
2. **Memory not higher.** The kernels take no scratch and allocate nothing. Go bytes allocated in a timed prefill are
   not higher in any cell, and the benchmark's allocations per tile are the same.
3. **Faster on at least 9 of 10 timed pairs.** `BenchmarkAttendTileFused_prefill`, the `f64exp` arm, serial, old tree
   against new: at least 9 of the 10 pairs of each of its seven shapes. The tile is the unit that changes, so it carries
   this condition. The prefill cells are the consumer's number: each is reported with its win count and held to no
   regression (no cell's median slower by more than 1%).
4. **It replaces code.** The strip kernel replaces the per-group call and the Go add for every span it can match, and
   the softmax kernels replace the bodies of the two Go loops.

Attention is 37% and 21% of the two models' x86 prefill at 3,900 tokens and 9% and 5% at 512 (PF8c's per-operation
table), so a 512-token cell can gain a few percent at most, which is why the cells are not held to 9 of 10.

| outcome | what follows |
|---|---|
| all four hold, and no cell's median is slower by more than 1% | the kernels ship and the pin moves; this record says which cells show the gain on 9 of 10 pairs |
| a hash differs | nothing ships |
| a benchmark shape wins fewer than 9 of 10 | no kernel ships; aikit records the dead end and the pin stays |
| all four hold, and a cell's median is slower by more than 1% | parked: the maintainer decides |

**Design.**

- **Tier:** day. **Testing tier 1:** small real models at the prompt lengths where the f32 attention path runs. Tier 0
  carries the identity: aikit's kernel tests against the Go they replace, and the hash checks above.
- **Machine:** an AMD Ryzen 9 5900XT (16 cores, 32 threads, 64 GB), `GOMAXPROCS=12`, frequency settings as found and
  printed in the window's header.
- **Kernel part:** five rounds of four processes, old new new old (`window.sh`, `kcell.sh`), `-benchtime 2s`. The first
  old of a round is matched with its first new and the second new with its second old: 10 pairs a shape, 70 in all
  (`kpairs.py`).
- **Prefill cells:** Qwen2.5-Coder-0.5B and 1.5B at 512 and 3,900 tokens, the Q4_K_M files (PF8c's `models.sh`). Four
  processes a cell, A K K A, through PF8c's `cell.sh`. A is goinfer main built against aikit `653f3bc`, the commit the
  kernel branch starts from; K is the same code built against the branch (`build.sh`). A process loads the model, warms
  up, runs one untimed pass at the cell's depth, then times `Generate(ids[:depth], 1)` to its first token five times.
  Reading j of A's i-th process is matched with reading j of K's i-th process: 10 pairs a cell, 40 in all. A pair is
  one ratio; nothing is pooled (PF8c's `pairs.py`).
- **Cell validity:** the repository's void rule, through `repotool void-rule`. A process starts only with the 1-minute
  load average not above 8.0 (half the cores), all-CPU busy no more than 5% over 3 s and the available memory not below
  its need, and is void when system swap grows at all while it runs, when it exits non-zero or prints too few
  readings. A void process voids its round or cell, which runs again whole, once, after the others; the record lists it.
- **Fit check:** needs of 1,000 and 2,200 MiB (PF8c's readings) against about 60,000 MiB available.
- **Reused readings:** none.
- **Instrument:** `go test -c` binaries, of aikit's `linalg/attn` package and of the decoder package with PF8c's two
  harness files. One toolchain builds every binary.
- **Noise:** the noise registry has no entry for either harness. N is the rule's own 9-of-10 form.
- **Never-swap:** the void rule's swap term.
- **Stopping rule:** fixed N. One window, no early stop, no extension, no second window because of how the first reads.
- **Ambiguous band:** the parked row.
- **Cost:** about 30 minutes under the exclusive timing lock: 20 benchmark processes of about 25 s, 16 prefill
  processes (the longest, the 1.5B at 3,900 tokens, about 2 minutes each), and the waits for the load cap.

## Result

| condition | reading |
|---|---|
| 1. same bits | 24 of 24 real-checkpoint hashes, at `GOMAXPROCS` 12 and 32; aikit's two hashes the same, AVX2 on and forced off, on both x86 machines |
| 2. memory | 0 allocations per tile before and after; allocated bytes per prefill the same (table below) |
| 3. faster pairs, the tile | 70 of 70; every shape 10 of 10 |
| 4. replaces code | yes; a matmul span that is not a multiple of 4 keeps the old per-group loop |
| no cell slower by more than 1% | medians 1.11×, 1.00×, 1.06×, 1.01× |

All four hold and no cell's median is slower: the first row of the outcome table.

### The tile

`BenchmarkAttendTileFused_prefill`, the `f64exp` arm, serial, aikit `653f3bc` against `34de1b9`, the median of an arm's
10 readings (`kpairs.py`). A shape is head dim, keys in the prefix, and which rows of it the tile holds:

| shape | old (ms a tile) | new (ms a tile) | old (ns a score) | new (ns a score) | speed-up | pairs faster | each pair |
|---|---:|---:|---:|---:|---:|---:|---|
| hd64/nk3900/end | 14.40 | 9.89 | 7.72 | 5.30 | 1.46× | 10 of 10 | 1.462, 1.452, 1.458, 1.456, 1.455, 1.458, 1.456, 1.451, 1.463, 1.455 |
| hd64/nk3900/mid | 10.15 | 6.97 | 7.74 | 5.32 | 1.45× | 10 of 10 | 1.465, 1.442, 1.460, 1.454, 1.460, 1.450, 1.456, 1.455, 1.456, 1.449 |
| hd64/nk2048/head | 4.29 | 2.95 | 8.17 | 5.62 | 1.45× | 10 of 10 | 1.457, 1.449, 1.453, 1.455, 1.449, 1.454, 1.456, 1.453, 1.453, 1.454 |
| hd64/nk512/all | 1.14 | 0.79 | 8.66 | 6.00 | 1.44× | 10 of 10 | 1.457, 1.442, 1.445, 1.446, 1.446, 1.443, 1.450, 1.439, 1.445, 1.447 |
| hd128/nk3900/end | 18.91 | 14.09 | 10.14 | 7.55 | 1.34× | 10 of 10 | 1.353, 1.340, 1.339, 1.342, 1.340, 1.348, 1.343, 1.343, 1.343, 1.347 |
| hd128/nk512/all | 1.55 | 1.16 | 11.83 | 8.80 | 1.34× | 10 of 10 | 1.348, 1.335, 1.354, 1.343, 1.354, 1.342, 1.339, 1.339, 1.353, 1.346 |
| hd96/nk512/all | 1.34 | 0.97 | 10.24 | 7.38 | 1.39× | 10 of 10 | 1.389, 1.375, 1.388, 1.387, 1.389, 1.386, 1.391, 1.384, 1.380, 1.383 |

The benchmark reports 0 allocations per tile in every reading of both arms.

### Time to first token

A is goinfer built against aikit `653f3bc`, K the same code built against `34de1b9`; `GOMAXPROCS=12` (PF8c's `pairs.py`):

| model | prompt | before | after | speed-up | pairs faster | each pair | busy CPUs |
|---|---:|---:|---:|---:|---:|---|---|
| 0.5B | 3,900 | 5.703 s | 5.135 s | 1.11× | 10 of 10 | 1.101, 1.117, 1.114, 1.112, 1.108, 1.114, 1.109, 1.113, 1.118, 1.111 | 10.18 → 10.00 |
| 0.5B | 512 | 0.561 s | 0.560 s | 1.00× | 8 of 10 | 1.017, 1.032, 1.016, 1.044, 1.000, 0.995, 1.068, 0.991, 1.024, 1.003 | 9.14 → 9.09 |
| 1.5B | 3,900 | 14.133 s | 13.380 s | 1.06× | 10 of 10 | 1.060, 1.048, 1.058, 1.062, 1.056, 1.062, 1.054, 1.057, 1.045, 1.060 | 10.43 → 10.39 |
| 1.5B | 512 | 1.618 s | 1.609 s | 1.01× | 5 of 10 | 0.987, 0.979, 0.999, 1.046, 1.069, 0.987, 1.008, 0.966, 1.006, 1.025 | 9.93 → 9.95 |

33 of 40 pairs faster. The two 3,900-token cells show the gain on 10 of 10 pairs. The two 512-token cells show none:
their medians are level and their pairs spread from 0.97 to 1.07, which is the process-to-process spread of a
half-second reading and more than a third off 5% to 9% of the prefill could move. Against the default speed bar of
1.02×, the 3,900-token cells are above it and the 512-token cells are below; the four-condition rule decides a
bit-identical change.

### Memory

| model | prompt | peak resident memory of each process (MiB) | allocated per prefill (MB), 10 readings an arm | mallocs per prefill |
|---|---:|---|---|---|
| 0.5B | 3,900 | 951 / 951 → 949 / 955 | 236.8 to 237.0, median 236.90 → 236.8 to 237.0, median 236.90 | 16,496 to 16,546 → 16,491 to 16,555 |
| 0.5B | 512 | 709 / 709 → 711 / 709 | 53.5, median 53.50 → 53.5 to 53.6, median 53.50 | 8,638 to 8,680 → 8,639 to 8,674 |
| 1.5B | 3,900 | 1,940 / 1,944 → 1,939 / 1,938 | 474.3 to 475.0, median 474.50 → 474.2 to 475.2, median 474.65 | 19,212 to 19,308 → 19,233 to 19,302 |
| 1.5B | 512 | 1,476 / 1,476 → 1,420 / 1,474 | 101.6 to 101.8, median 101.60 → 101.6 to 102.5, median 101.60 | 10,009 to 10,094 → 10,005 to 10,081 |

The kernels are assembly with no stack frame and no scratch, so they cannot allocate. The allocated bytes of a prefill
move by up to 1 MB from reading to reading inside either arm. Three cells have the same median; the 1.5B at 3,900 tokens
reads 0.15 MB (0.03%) higher in K, with K's lowest reading below A's lowest. That is read as not higher. A reader who
holds the condition to the median of one cell alone should know it is there.

### Same results

- `amd64/hash.log`: goinfer built against the aikit it pins and against `34de1b9` gives the same FNV-64a hash of the
  last-row prefill logits for Qwen2.5-Coder-0.5B, 1.5B and Phi-3-mini, two prompts each, at 512 and 3,900 tokens, at
  `GOMAXPROCS` 12 and at 32: 24 of 24.
- `amd64/khash.log`: aikit's hash over 2,287 `MatmulBT` shapes and its hash over 384 fused-tile cases
  (`aikit_hash_test.go.txt`, run in aikit's attention package) are the same from `653f3bc` and `34de1b9`, with AVX2 on
  and with the `aikit_noavx2` build. The Intel laptop printed the same four lines.
- aikit's tests hold each kernel to the Go it replaces, and nine one-instruction changes to the three kernels each fail
  one of them.

### A second x86 machine

An Intel Core i5-8257U laptop (4 cores, 16 GB), outside the registered window: the same two commits and the same old
new new old order, five rounds at `-benchtime 2s`, with no timing lock and no void rule, at a load average of about 1
(`intel-laptop/`). The tile is 1.42× to 1.52× faster there, 70 of 70 pairs: 11.93 → 7.84 ns a score at hd 64 on a long
prompt's last rows, 13.48 → 8.99 at 512 keys, 15.79 → 11.14 at hd 128.

### Validity

- 36 of 36 processes valid (20 benchmark, 16 prefill), no void and no re-run. Window 21:23:37 to 21:42:42 PST on
  2026-12-09 (05:23 to 05:42 UTC on the 10th) under the exclusive timing lock. The longest wait for the gate was 19 s
  (188 s in all); the highest load average at a start was 7.87 against the cap of 8.0, the lowest available memory
  59,969 MiB, and no process ended with more system swap than it started with.
- The hash runs, the build and the smoke cells were untimed and held the lock shared.

### Setup

- AMD Ryzen 9 5900XT, 32 logical CPUs, 64 GB, Linux 7.3.4, `GOMAXPROCS=12`. As found: clock boost on, governor
  `powersave` under `amd-pstate-epp`, transparent huge pages `always`.
- **Builds:** go1.27.5 for every binary (`build.sh`, `amd64/build.log`, whose paths are shortened to `B` and
  `GOMODCACHE`). The goinfer code is `2be2205f9`, the main this branch started from. The window's log opens with the
  first 16 hex digits of each binary's SHA-256.

### What it does not say

- goinfer's main has moved since the builds: prefill's RoPE, norms and residual adds now fan out over rows, and the
  activation and row fan-out cap off arm64 went from 6 to 16. Those change other parts of a prefill, not the attention
  tile, so the seconds above are not today's main. The cells were not timed again on it.
- One machine in the registered window, at `GOMAXPROCS=12` with its clock boost on. Its default of 32 threads was hashed,
  not timed.
- Prompts under 512 tokens, exact prefill and decode were not timed. Every other amd64
  caller of aikit's `MatmulBT` with three rows or more takes the strip kernel too, to the same bits; none was timed.
  Phi-3-mini was hashed, not timed.
- The x86 attention worker cap was not touched.
- No peer comparison was re-measured; `docs/benchmarks.md` is unchanged.

## Files

- `window.sh`, `kcell.sh`: the window and its benchmark cells. `kpairs.py`: the benchmark's pairs from a window log.
- `build.sh`: how the binaries were built, and which aikit each links.
- The prefill cells, their pairs and the hash check are PF8c's `cell.sh`, `models.sh`, `pairs.py` and `hash.sh`.
- `amd64/`: `window.log` (every gate and reading), `hash.log`, `khash.log`, `build.log`.
- `aikit_hash_test.go.txt`: aikit's before-and-after hash, copied into its attention package as a `_test.go` file.
- `intel-laptop/`: the second machine's benchmark log, with the script that ran it and the one that pairs it.
