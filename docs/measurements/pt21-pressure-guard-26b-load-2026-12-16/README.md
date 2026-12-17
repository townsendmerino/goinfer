# PT21: why the load-time memory-pressure guard aborts the 26B's CUDA load (2026-12-16)

A read-only diagnosis, asked for by the maintainer on 2026-12-16 ("Yes, diagnose it"). No threshold, guard code or flag was
changed, and the guard was never bypassed. This record proposes options and implements none of them.

## Question

The load guard (Linux rule: `internal/runtime/mem/probe/pressure.go:classifyLinuxPressure`, applied by
`internal/guard/swapguard/pressure.go:PressureEvaluator.checkTrip`) is critical at PSI memory `full avg10 >= 10%` or
`some avg10 >= 25%`. While it is armed it polls every 0.5 s, and a single critical sample aborts the load. On this box it
aborted most loads of `gemma-4-26B_q4_0-it.gguf` within seconds of the expert cache's pinned allocation, on the old
binary with `--moe-cache-experts` as well as on the new one. Why?

## Setup

- **Box:** RTX 2070 SUPER (8 GB), driver 620.70.06; amd64, 16 cores, 64 GB RAM. Kernel 7.3.4-202 (Fedora 44 based),
  MGLRU on (`lru_gen/enabled` 0x0007), THP `enabled=always`, `defrag=defer+madvise`, `shmem_enabled=advise`,
  `swappiness=10`. Swap: an 8 GB zram device (about 4.1 GB in use, from other processes) and a 69 GB NVMe partition.
  `~/models` is btrfs with `compress=zstd:1`.
- **Checkpoint:** `~/models/gemma4-26b-gguf/gemma-4-26B_q4_0-it.gguf`, loaded through its existing CUDA sidecar
  `gemma-4-26B_q4_0-it.int4.cuda.v19.giw` (14.6 GB). Nothing under `~/models` was written or deleted.
- **Binary:** `backend/cuda/cmd/chat`, built `-tags cuda` at 933df4e9e, the head of #1816, which merged as 2c4489b7f.
  Default flags, so backend auto and the expert cache chosen automatically: `--temp 0 --max 16`.
- **Conditions:** 2026-12-16, 15:50–16:01 PST. Timing lock held, Immich paused for the run and resumed after.
  1-minute load average at cell start: 2.02 (warm) and 2.70 (cold). MemAvailable at start: 58.9 GB and 59.0 GB.
- **Instrument:** `psi_sample.py` (this directory) runs the command and samples every 0.5 s, from 5 s before it starts
  to 10 s after it exits. It records:
  - `/proc/pressure/memory` (some/full avg10 and the stall totals);
  - the cgroup's `memory.pressure`;
  - `/proc/meminfo` (MemFree, MemAvailable, Cached, Dirty, Mlocked, Shmem, SwapFree);
  - the reclaim and swap counters in `/proc/vmstat`;
  - the process's VmRSS, VmSwap, RssAnon, RssFile, RssShmem, VmLck and VmPin.

  `run.sh` drives the two arms:
  - **warm:** `fadvise.py warm` reads the sidecar and the gguf through the page cache first;
  - **cold:** `fadvise.py cold` drops their clean pages with `POSIX_FADV_DONTNEED` first.

  Before each start it waits for `some avg10 < 1%`.
  `summarize.py` splits a CSV into phases, works out the instantaneous stall from the `total` counters, and applies the
  guard's critical rule to every sample. The samples are `warm.csv.gz` and `cold.csv.gz`, and the program output is
  `warm.out.txt` and `cold.out.txt`. The guard lines of the nine earlier 26B gguf loads that day (taken with `rss_sample.py`, without the PSI
columns) are in `earlier-loads-2026-12-16.txt`.

## What happened

| arm | sidecar pre-read ("not in memory: reading its 14.6 GB once") | build (guard armed) | outcome |
|---|---|---|---|
| warm | 128 s; full avg10 peaked at 10.9% (critical) at 37 s, **before the guard armed** | 17 s; **TRIPPED** at 143.9 s: `kernel memory pressure critical (PSI some avg10=15.4%, full avg10=15.2%)` (the PSI-critical branch) | aborted |
| cold | 201 s; avg10 peaked at 3.0% | 20 s; avg10 0.0% throughout | loaded in 19.8 s, decoded at 39.8 tok/s (16 tokens) |

The warm "warm-up" did not keep the file in cache: `fincore` showed 2.8 GB of the 13.6 GB sidecar resident after a
full read, which is why the decoder pre-read it again.

**Neither arm swapped.** VmSwap stayed at 0 MB in both. System-wide `pswpin`/`pswpout` stayed at 0/128 pages through the
warm build, and at 0/640 through the cold build. MemFree never fell below 22.5 GB, and MemAvailable never below 46.7 GB.
Direct reclaim was close to zero: `pgsteal_direct` was 12,391 pages over the whole warm build.

Most of the 26B loads earlier the same day stopped the same way. Of 11 loads of this gguf, 7 tripped; every trip was
the PSI-critical branch, never the VmSwap or swap-growth branches. The 4 that completed (two of them on the old binary's CPU fallback) all had VmSwap 0. The trips
came in two kinds:
- **(A) at arming:** the guard's first sample was already critical (`baseline pressure=critical`, trip at the arming
  instant, 21–57% avg10). That pressure came before the guard started: the load's own pre-read, or IO just before it.
- **(B) mid-build:** a trip 4.5–92 s after arming, at 11–17% avg10, while the build was filling host memory: the
  pinned expert copy on the new binary, the whole-expert upload on the old one. The warm arm here is one of these.

## Mechanism

**The stall PSI counts is the load refaulting its own file pages, which kswapd evicts while memory is plentiful.
It is not swap, and it is not a shortage of memory.** In the warm arm's build:

| t (s) | stall in the last 0.5 s | `pgsteal_kswapd` | file refaults | MemFree | the process's RssShmem |
|---|---|---|---|---|---|
| 140.7 | 12% | +109,501 | +8 | 22.7 GB | 10.7 GB |
| 141.2 | 36% | +176,977 | +209 | 23.1 GB | 11.0 GB |
| 142.7 | 71% | 0 | +2,225 | 22.5 GB | 11.8 GB |
| 143.2 | 79% | +49,987 | +2,306 | 22.7 GB | 11.8 GB |
| 143.7 | 73% | 0 | +3,764 | 22.6 GB | 11.8 GB |
| 144.2 | 36% | +50,023 | +1,871 | 23.5 GB | (aborting) |

1. **kswapd reclaims with tens of GB free.** The Normal zone's order-0 high watermark is 184 MB, against 22–39 GB free.
   The reclaim is therefore not for order-0 pages. `/proc/buddyinfo` showed 7 free order-9 blocks and no order-10
   blocks: free memory is plentiful but fragmented.
   - **Leading explanation, not traced (that needs root):** high-order allocations wake kswapd with an order, and
     kswapd evicts order-0 pages to assemble contiguous blocks. The candidates are THP faults (`enabled=always`),
     large page-cache folios on readahead, and the pinned host allocation.
   - **What the counters do show:** during the warm pre-read kswapd stole 3.58M pages (13.7 GB) while a 14.6 GB file
     was being read. During the cold pre-read it stole 8.4M pages (32 GB), with free memory never below 42.9 GB.
     `compact_stall` rose 218 in the 17 s warm build against 56 in the 20 s cold build.
2. **The pages it evicts include the sidecar's.** The pre-read and the build read the sidecar's mapping. kswapd evicts
   those pages, the load touches them again, and each touch is a **workingset refault**, which the kernel counts as a
   memory stall (thrashing). There were 2.89M file refaults (11 GB) during the warm pre-read. The 71–79% stall in the
   table is the build refaulting sidecar pages after RssShmem (the pinned expert copy) stopped growing at 11.8 GB.
3. **avg10 is a 10 s exponential average, updated every 2 s.** One update with stall fraction `s` adds about
   `0.18 × s` (that is, `1 − e^(−2/10)`). From a calm start, a single 2 s window at 55% or more reaches full avg10
   10%, and the guard trips on it. In the warm build the system-wide stall totalled 1.9 s out of 17 s, nearly all of
   it in one 2 s burst, and that burst alone aborted the load.
4. **Cold vs warm.** The cold arm started with 45.7 GB free and the model files out of cache. The pinned copy filled at
   about 1.1 GB/s with stall at 0%, and there was nothing of the sidecar's left to refault. The warm arm started with
   35 GB of page cache, much of it just-read sidecar, and less contiguous free memory. A "warm" load is the one that
   refaults, which matches the earlier observation that warm loads tripped and cold ones did not.
5. **Mode (A) has the same cause, earlier.** The pre-read happens before the guard is armed, and its own refault
   stall can leave avg10 at or above 10%. The guard's first poll then reads critical and aborts the load at once.

**The pinned allocation itself is not what PSI is counting.** In the cold arm, 12.3 GB of pinned host memory was
allocated and filled with no stall at all. PSI counts the refaults that eviction causes around it.

**Not explained here:** why the pre-read runs at 73–114 MB/s from NVMe. The mount is `compress=zstd:1`, and the evict
and refault churn above slows it, but the rate was not taken apart.

## Swap with the guard's verdict only logged

No existing test hook logs the guard's verdict without acting on it. The only way past it is `GOINFER_SWAP_GUARD=off`,
an operator bypass, and that needs the maintainer's word, so it was not used. The figures for loads the guard let run
are these:
- the cold arm and the four completed loads earlier in the day: VmSwap 0, no swap I/O in the build;
- the warm arm up to its trip: VmSwap 0, 128 pages swapped out system-wide.

Nothing in these samples suggests the aborted loads were heading for swap.

## Options for the maintainer (none implemented)

Each option changes a guard rule or threshold, which is the maintainer's call.

1. **Count stall only from the moment the guard arms.** Ignore `avg10` and difference the PSI `total` counters from
   the arming sample, so pressure from before the guard (mode A, or IO beforehand) cannot trip it.
   - *Changes:* every mode (A) trip goes away.
   - *Risks:* a box that is already thrashing when the load starts is caught only once the load adds stall of its own,
     about one PSI update later.
2. **Require the stall to be sustained during a load,** for example full stall of 10% or more in each of N consecutive
   PSI updates, or 3 s of full stall within a 30 s window, measured from the totals.
   - *Changes:* a single 2 s refault burst (mode B) no longer aborts the load.
   - *Risks:* real thrashing is caught 10–30 s later, and more swap can build up before the abort. The per-process
     VmSwap trip (+512 MiB) and the system backstop stay armed, and they are the guard's direct measure of swap.
3. **During a load, trip on PSI only together with evidence of swap** (swap-in/out I/O or VmSwap growth). This is the
   shape the serving guard's warn-plus-I/O rule already has. Keep a much higher PSI-only backstop, such as
   full avg10 ≥ 50%.
   - *Changes:* page-cache thrashing without swap no longer aborts a load.
   - *Risks:* a load that slows the box through page-cache churn alone is allowed, and memory trouble that never shows
     up as swap (such as a zram device that is full) is caught only at the backstop.
4. **Reduce the load's own refaults instead of changing the guard.** Possibilities:
   - fill the pinned expert cache with `read()` rather than through the mapping, so a refault cannot happen;
   - skip or shrink the pre-read when the file will not stay cached (it re-read 11 GB here);
   - allocate the pinned cache before the pre-read, so reclaim happens while there is little of the model to evict.

   This would also make loads faster: 128 s of pre-read against a 14 s build.
   - *Changes:* load-path code only; the guard is unchanged.
   - *Risks:* touches the sidecar load order, needs its own measurement, and may not remove kswapd's high-order
     reclaim, which other processes' allocations also cause.
5. **Raise the threshold**, for example full avg10 from 10% to 20% or 25%.
   - *Changes:* the mode (B) bursts measured here (11–17%) would pass, but the mode (A) readings (21–57%) would not.
   - *Risks:* the bluntest option. A 2 s burst at 100% stall still reads about 18%, so the change only moves the edge,
     and the right threshold differs between machines.
6. **Tune the box** (outside the repo): THP `enabled=madvise`, or compact memory before a timed load.
   - *Changes:* likely less high-order kswapd reclaim on this box.
   - *Risks:* system-wide and needs root; it affects other workloads (Immich among them); and it hides the behaviour a
     user's machine would show.

**Recommendation:** 1 with 2. Measure stall from the arming sample, and require it to be sustained, while leaving the
VmSwap and backstop trips as they are. Together these remove both modes seen here, and the guard keeps catching swap,
which it is there to prevent. 4 is worth doing separately for load time.
