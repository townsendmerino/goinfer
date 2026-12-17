# PT21: why the load-time memory-pressure guard aborts the 26B's CUDA load (2026-12-16)

A read-only diagnosis, asked for by the maintainer on 2026-12-16 ("Yes, diagnose it"). No threshold, guard code or flag was
changed, and the guard was never bypassed. This record proposes options and implements none of them.
The maintainer then chose options 1 and 4; their implementation and measurements are the last section, "Follow-up, same
day".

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

## Follow-up, same day: options 1 and 4, implemented and measured

The maintainer chose options 1 and 4 together on 2026-12-16. Option 1: the load guard judges PSI by stall accumulated
since it armed, over the 10 s that avg10 covers, and never by avg10 carried in from before arming. The thresholds and
every other trip are unchanged. Option 4: the CUDA expert cache's pinned fill reads each member from the `.giw` with
`pread` instead of through the mapping. Both are in the branch `pt21-guard-load-fix`. Its PR names the commits.

Setup is as above: RTX 2070 SUPER 8 GB, driver 620.70.06, `gemma-4-26B_q4_0-it.gguf` loaded through its
`int4.cuda.v19.giw` sidecar from `~/models` (NVMe), greedy, 16 tokens, the photo server paused, and the timing lock held.
Each load started at a 1-minute load average between 0.8 and 3.0 (16 cores), with at least 59 GB of `MemAvailable`. Binaries:
- B0 is `origin/main` d74b2ebf8, the base of the branch.
- B1 is the branch with both changes (6b471b4d2).
- B2 is B1 plus a candidate that skipped the pre-read; it was dropped, see below.

`run2.sh` drives the loads ("cold" drops the sidecar and the gguf from the page cache, "warm" reads the sidecar once first).
`summ2.py` prints the table below from `fix/*.out.txt` and the 0.5 s samples beside them. Its "since-arming" column is the
fixed guard's reading over the sample: the worst 10 s window after arming as a percentage of the critical line, where
100% or more trips.

| loads | pre-read | load (guard armed) | tripped | since-arming worst | VmSwap peak | swap pages in/out over the load |
|---|---|---|---|---|---|---|
| PT21 warm (B0's parent 933df4e9e, above) | 127.3 s | aborted | **yes** | **183%** | 0 MB | 0/128 |
| PT21 cold (same) | 200.0 s | 19.83 s | no | 1% | 0 MB | 0/640 |
| B0 cold, then warm ×2 (`series-01`, `-02`, `-12`) | 164.8 s; none | 12.71; 12.61, 12.64 s | 0 of 3 | 0% | 0 MB | 0/0 |
| B1 cold (`series-03`, `abba-01`, `abba-07`) | 164.8, 173.5, 166.8 s | 12.74, 16.79, 12.90 s | 0 of 3 | 0–5% | 0 MB | 0/0 |
| **B1 warm series** (`series-04` to `-11`) | none | 12.655–12.698 s, mean 12.681 | **0 of 8** | 0% | 0 MB | at most 1/0 |
| B1 warm (`abba-02`, `-08`) | none | 12.82, 12.65 s | 0 of 2 | 0–3% | 0 MB | 0/0 |
| B2 cold (`abba-03`, `-05`) | 158.7, 167.5 s | 21.81, 12.92 s | 0 of 2 | 2–6% | 0 MB | 0/0, 33/0 |
| B2 warm (`abba-04`, `-06`) | none | 12.71, 12.62 s | 0 of 2 | 0% | 0 MB | 0/0, 1/0 |

**The guard change removes the at-arming trips (kind A) and not the mid-build ones (kind B).** Replayed through the fixed
rule, PT21's tripped warm load still trips. Its stall arrived after arming: 1.8 s of full stall between 140.7 s and
144.2 s, during the pinned allocation, while kswapd evicted the sidecar's pages and the load refaulted them. The fixed
rule crosses full 10% at 143.2 s, 0.7 s before the old rule tripped. Of the 7 trips listed under "What happened", 2 were
kind A, which the fix removes, and 5 were kind B, which it does not. Option 2 (require the stall to be sustained), or a
threshold change, is what would decide kind B. Both need the maintainer's word and are not part of this change.

**Today's 20 loads cannot show kind B either way, because the box was not in PT21's state.** A warm read stayed
resident: `fincore` showed all 13.6 GB of the sidecar cached, against 2.8 GB in PT21. kswapd stole nothing in 15 of the
20 loads, and B0 did not trip either (0 of 3). The first loads of the run (`abba-01` to `-03`) did see reclaim,
0.3–2.2 M kswapd steals and up to 190 k refaults, and reached at most 5% of the line. The 0-of-8 warm series shows that
the new binary loads cleanly and the fixed rule does not trip spuriously. It is not evidence that the PT21 condition is
fixed.

**The pread fill made no measured difference to load time.** Warm loads read 12.681 s mean on B1 (8 loads, range 0.043 s)
against 12.61 and 12.64 s on B0, and cold-after-pre-read loads read 12.74 s on B1 against 12.71 s on B0. Both are within
0.6%. It changes where a refault happens, in `read` rather than in a fault on the mapping. It does not stop kswapd
evicting the file, and the kernel counts a read refault of a workingset page as memory stall just as it counts a fault.

**The pre-read stays.** It is not part of the CUDA load. It is the sidecar's freshness self-check: it calls
`decoder.selfCheck`, which loads the `.giw` on the CPU backend before the CUDA load starts, so the guard has not armed
yet. A stack taken at the read shows the path:
`modelload.Load → EnsureSidecarForLoad → sidecar.CacheFresh → selfCheck → Load(Backend "cpu") → prepareColdLoad`.

The pre-read costs what the disk costs. 14.6 GB at the 87 MB/s measured above is 168 s, and the cold pre-reads read
158.7–173.5 s.

B2's "skip the read-first when the backend builds its own copy" never fired, because the backend at that point is the
self-check's CPU backend: B2's cold loads still pre-read (158.7 and 167.5 s). Making the skip fire would move the same disk
read into the guarded build. B1's one cold build that refaulted (`abba-01`) took 16.8 s, against 12.7 s once cached. That
puts the read inside the guard's window, which is the opposite of what this change is for.

The pinned cache cannot be allocated before a read that happens in an earlier, separate load. Whether the freshness
check needs a whole CPU load of a 14.6 GB bundle is a separate question, and is not taken up here.

## Second follow-up, same day: option 2, a sustained stall

The first fix left the mid-build trips (kind B) in place. The maintainer then chose option 2 on 2026-12-16: the load
guard's PSI window goes from 10 s to 30 s, at the same percentages. A trip now needs 3 s of full stall, or 7.5 s of some
stall, within 30 s after arming.

Replayed through the rule (`fix/summ2.py --window 30`), PT21's tripped warm load peaks at 62% of the line, and does not
trip. It peaked at 183% under the 10 s rule. That load was aborted at 143.9 s, so the samples stop there: a stall later in
its build is unobserved. The other 21 loads recorded today peak at 2% or less under the 30 s rule.

What it costs: stall that continues is caught later. 50% full stall from arming trips after 6 s, where the 10 s rule
tripped after 2 s; `TestLoadPressure_PSIStallMustBeSustained` holds it inside the window. The swap trips are unchanged and
still catch swap directly: server VmSwap +512 MiB, and system swap +4096 MiB.
