# PT19 on Linux: the serving pressure guard under real memory pressure

**Result, 2026-12-18: run 1 PARTIAL, run 2 PASS.** In run 2 the swap-out, swap-in and PSI readers each tripped the serving guard. Every trip
cleared by itself after about 30 s of calm, and the next request got a 200. There was no trip without a hog or with one that fitted. All of the
swap went to zram, which is compressed RAM: **no page reached the disk partition**. § "Result" has the limits of this and two findings.
Run 3 PASS, on the rule changed for the first finding: swap to zram no longer trips the guard, and memory stall still does.

Registered 2026-12-18, before any run. It answers `docs/code-notes/guards.md` § "What has not been shown": "None of the Linux
readers has been exercised under load on Linux hardware". Tier 1, one small model, no speed published. The scripts are adapted
from the macOS run's (`docs/measurements/pt19-mac-thrash-2026-12-17/`). No guard threshold, bypass flag or product code changes.

## Registration

**Question.** When the server's cgroup is short of memory, or swap is moving, does the serving guard trip by the rules in
guards.md, clear by itself, and serve again? With no hog, and with a hog that fits, does it stay untripped?

**The machine.** A Ryzen 9 5900XT, 64 GB (62.6 GiB), Linux 7.3.4, cgroup v2, swappiness 10. Swap is an 8 GB zram device (priority
100, about half used by other processes) and a 69 GB NVMe partition (priority -1); zswap is on. Because the partition is there,
the guard does not take its zram-only path.

**Containment.** Server and hog run in two scopes under one user slice, `pt19.slice`, with MemoryHigh 5 GiB, MemoryMax 6 GiB and
MemorySwapMax 3 GiB. Only that slice is squeezed. The guard reads its own cgroup's PSI and every ancestor's, so it sees the slice's
stall. The client, the sampler and the watchdog run outside the slice. The hog asks to be killed first. A watchdog kills it when
MemAvailable falls under 20 GB, free disk falls under 20 GB, a reading fails, or 30 minutes have passed.

**Load.** `serve` built at this branch's HEAD (`main` at `acaabe24e` plus this folder; it has #1884 and #1888), Qwen2.5-Coder 1.5B
int4 from `~/models`, `-backend cpu -ctx 4096`, `GOINFER_SWAP_GUARD` unset. A client sends one request after another, about 200
prompt tokens and 64 decoded. The hog's pages are random bytes, so zram cannot shrink them.

**Steps.** In the middle steps zswap is off for the slice (MemoryZSwapMax 0), so that swapped pages go straight to a swap device, where
`pswpin` and `pswpout` count them.

| step | hog | what it aims at |
|---|---|---|
| control | none, 120 s | no trip |
| fit | 1 GiB, all resident, 60 s | no trip |
| swapout | its own scope at 1 GiB; grows past it at 24 MiB/s | swap-out over 128 MiB in 10 s |
| swapin | its own scope at 1 GiB; 0.3 GiB over, then pages touched in order at 5 MiB/s | swap-in over 32 MiB in 10 s with some swap-out |
| psi | MemorySwapMax 0; the hog leaves the server's mapped weights about a third of their size | PSI some >= 25% or full >= 10%, with no swap |
| thrash | anonymous memory alone 1 GiB over the slice's MemoryHigh, rewriting a random 1 GiB a second, zswap as the system has it | any trip |

Each hog runs for at most 90 s and is killed 15 s after a trip. The step then waits until the guard has cleared and a later request got a
200, and watches 30 s more.

**What must happen.** The guard polls every 2 s. A reader past its threshold in three samples in a row, a second apart, must trip it
within 10 s. For swap I/O that is judged over 8 s, the shortest window a 2 s poll can be using. The trip must clear by itself within
35 s of the start of unbroken calm (30 s, two polls and a sample): PSI some under 5% and full under 1%, no swap-out in 10 s, swap use
up by no more than 64 MiB, and no swap-in that would trip. The next request must get a 200.

**Outcomes, by step.**
- `pass`: the aimed reader tripped it, and it cleared and served. `pass-other-reader`: another reader tripped first; the aimed one is
  not shown.
- `red-no-trip`, `red-no-clear` (still tripped 150 s after the trip and the kill; avg10 alone needs up to 46 s to decay),
  `red-no-200`, `red-false-trip` (a trip in control or fit with no reader past a threshold): a defect, recorded and reported, not fixed
  here.
- `not-reached`: no reader passed its threshold. `slow-clear`, `re-tripped`, `trip-unmatched`: recorded as partial.
- Overall PASS needs both controls clean and all four hog steps `pass`. Anything else without a red is PARTIAL.

**Not reachable here, and not claimed:** system swap 4,096 MB over the baseline (the slice may swap 3 GiB), a swap device 85% full and
filling (77 GB of swap), the zram-only path, WARN with 64 MiB of swap I/O unless it happens to come first, and the load guard's trips.

**Void** (listed, re-run, never pooled): the timing lock not held exclusively; another goinfer server, llama.cpp server or Go test binary
running; MemAvailable or free disk under 30 GiB at the start; the slice's limits not reading back as set; the server exiting; the
watchdog firing; a trip in control or fit while something outside drove a system-wide reader past its threshold.

**Stopping.** The first void or red that leaves the guard shut, or 30 minutes. The ladder is not extended and no size is raised after
the fact. Expected wall time 15 to 18 minutes, after a smoke of about 2 minutes without a hog.

**Files.** `run-pt19-linux.sh`, `hog.py`, `client.py`, `sampler.py` (one row a second), `watchdog.py`, `step_wait.py`, `grade.py` and
`grade_selftest.py` (27 synthetic checks; passing before the run). Logs go to `~/goinfer-logs/pt19-linux-pressure/<stamp>/`.

**Smoke, 2026-12-18 09:44 PST, no hog, not part of the result: PASS.** 63 samples with every field read, three requests all 200, no trip, and
the slice's limits read back as set. The server held 303 MiB anonymous and 985 MiB of mapped weights. Three changes followed, before any
hog ran: the prompt went from 611 to about 200 tokens (a request took 20 s), the thrash hog is sized on anonymous memory (on the total it
would have pushed out only file pages), and a blank field in the heartbeat line was fixed. An earlier start at 09:43 was refused because
the start check matched an unrelated idle process named `server`; the pattern now matches serve binaries only.

That smoke (09:44:05 to 09:45:12) overlapped another job's download and unpacking of about 650 MB on the same NVMe disk, which began at
09:44:20. It had ended by 09:49:43, before run 1 started at 09:56:06, so no step of a run is affected.

## Run 1, 2026-12-18 09:56 PST, as graded: PARTIAL (`results-1/`)

`ok, ok, pass-other-reader, pass, not-reached, not-reached`. Nothing is red and nothing is void. The reading is with run 2's, below.

## Amendment before run 2, 2026-12-18

Written after run 1 was graded and before run 2 started. Run 1 stands as graded and is not pooled with run 2. The thresholds, the outcomes,
the grader, the slice's limits and the void rules are unchanged.

1. **Why a second run: the hog was not the one registered.** It made its memory with Python's `bytearray(n)`, which writes zeros to every
   page. Past the limit, those zero pages went to swap. The kernel gives a zero page a swap slot but does no I/O for it: it counts it in
   `swpout_zero`, not in `pswpout`. So swap use rose 1.8 GiB in 26 s while `pswpout` moved 4 MiB, the `thrash` hog never got as far as
   its random pages, and `swapout` did not test the swap-out reader. The hog now uses an anonymous mapping that nothing writes first.
2. **The `psi` step gets 16 reader processes** in the hog's scope, reading random pages of a 2 GiB stretch of a file they cannot keep in
   memory. In run 1 PSI there peaked at 6.9%, and after one request the server's own memory check answered 413, so its load stopped.
   The hog's anonymous size is by the same rule as before, and MemorySwapMax is still 0.
3. The control is 60 s, and the run's cap is 17 minutes, so that both runs together stay inside 30.
4. The sampler also records the zero-page counters and the server cgroup's io PSI and file refaults.

## Result

**Provenance.** A Ryzen 9 5900XT, 64 GB, Linux 7.3.4; Qwen2.5-Coder 1.5B int4 from `~/models` on the CPU; exclusive timing lock; load average 1.3
(run 1) and 5.3 (run 2) at the start, 58 GiB available. Run 1: 09:56:06 to 10:08:55 PST, `serve` built at `04a6867d3`. Run 2: 10:47:49 to
10:59:58 PST, built at `9f1a6293f`. The run logs show
different hashes for these two, because a line was removed from the commit messages before the push; the trees are identical. Both commits are this folder on top of `main` at `acaabe24e`, with no product code changed. The watchdog never
fired, MemAvailable never fell under 51 GiB, the cgroup recorded no OOM kill, and the server survived both runs.

**What the server armed:** "PSI some>=25% or full>=10%, active disk swap I/O, or system disk swap +4096 MiB (auto-recovers after 30s calm)",
`zram_only=false`. The load guard armed too, with the server's `VmSwap` at +512 MiB, and did not trip.

| step, run 2 | tripped by | highest PSI some, 10 s swap-in, swap-out | cleared after the kill | calm before the clear | grade |
|---|---|---|---|---|---|
| control | no trip | 0%, 0.3 MiB, 0 | | | ok |
| fit | no trip | 0%, 0.1 MiB, 0 | | | ok |
| swapout | swap-out, +131.1 MiB in 10 s | 4.4%, 4.7 MiB, 295.8 MiB | 49 s | 32 s | pass |
| swapin | swap-in, +32.8 MiB in 10 s | 0.9%, 51.2 MiB, 113.3 MiB | 40 s | 31 s | pass |
| psi | PSI, some and full 16.8% | 58.3%, 1.3 MiB, 0 | 74 s | 31 s | pass |
| thrash | swap-out, +177.2 MiB in 10 s | 50.0%, 989 MiB, 1,524 MiB | 72 s | 32 s | pass |

- **The cgroup readers.** In the `psi` step the guard tripped on 16.8%. That was the slice's figure, the server's parent cgroup; the server's own
  cgroup read 10.3% and the system 13.7% in the same second. So the reading the guard acted on was an ancestor's.
- **Run 1** showed the swap-in reader twice (+63.2 and +38.3 MiB in 10 s, cleared 40 s and 38 s after the kill, then a 200). Its `swapout` was tripped
  by swap-in, and its `psi` and `thrash` steps passed no threshold. The amendment says why its hog was not the one registered.

**Which device took the swap: zram, all of it.** The NVMe partition held 69.3 MiB in every sample of both runs, while zram use went up to 6.7 GiB, 2.4 to 2.7 GiB over
its start. In `thrash`, with zswap left on, zswap also held up to 1.2 GiB, which `pswpout` does not count until it is written back.

**Not reached, so still not shown on Linux:** swap to a real disk; system swap 4,096 MiB over the baseline (2,470 MiB at most in run 2, 2,755 in run 1);
a swap device 85% full and filling; the zram-only path; WARN with 64 MiB of swap I/O as the first trip; any trip of the load guard; any other
model, or a GPU backend.

### Two findings

Neither broke a rule in guards.md at the time, so neither is graded a defect. The first has since been acted on (run 3, below).

1. **A neighbour's swapping to RAM closes a healthy server.** In `swapout` and `swapin` only the hog was over its limit. The server swapped nothing, its
   own cgroup's PSI stayed at 0.0%, and its requests took their usual 6 to 9 s until the trip. The guard then refused every request for about a minute each time,
   naming "active disk swap-out" and "swap-in", for pages that went to zram. The I/O-rate rule is system-wide, and it is skipped only when every
   swap device is zram: one idle disk partition beside zram turns it on for zram traffic too.
2. **A server can be badly slowed with PSI under its threshold.** In run 1's `psi` step the server was left with about 0.4 GiB of its 1.1 GiB resident
   and one request took 64.0 s, against 6 to 9 s normally. PSI peaked at 6.9% and nothing tripped. A likely cause, not tested: PSI is averaged over the
   busy CPUs, so one thread waiting for a page while 15 others run reads about 6%. The server's per-request memory check did act, answering
   413 to the next 23 requests.

## Run 3, registered 2026-12-18 before it runs: the rule after finding 1

The maintainer approved a change for finding 1 on 2026-12-18: with zram beside a disk partition, the serving guard's I/O-rate trips read the
partition's own counters and its 4,096 MB trip the partition's own use. Run 3 is the same script, steps, hog, limits and caps, on the `serve` built
from the branch that makes the change. It is graded with `grade.py --zram-not-disk`.

- **Must hold:** the startup line names the partition; `control`, `fit`, `swapout` and `swapin` do not trip and answer no 503; `psi` and
  `thrash` trip on PSI, clear by themselves within 35 s of calm, and the next request gets a 200.
- **Red:** a trip in any of the first four; no trip in `psi` or `thrash` while PSI is past its threshold in three samples in a row; no clear; no 200.
  If `thrash` does not pass the PSI threshold it is `not-reached`, and the run is PARTIAL.
- **Void** as before, and also if the disk partition's swap use moves during the run.
- The grader's new mode was checked against run 2, which ran under the old rule: it grades `swapout` and `swapin` there `red-false-trip`.

### Run 3, 2026-12-18 23:01 to 23:13 PST: PASS (`results-3/`)

`serve` built at `88388f0bb`; load average 4.0 and 57 GiB available at the start; the exclusive timing lock; `GOINFER_SWAP_GUARD` unset. The guard
said "active disk swap I/O (on nvme0n1p4; zram is not counted)". The partition held 69.2 MiB in every sample. `/health` went unread in one sample of 720.

| step | highest 10 s swap-in, swap-out, all to zram | highest PSI some | guard | requests |
|---|---|---|---|---|
| control | 0, 0 | 0% | no trip | 8, all 200 |
| fit | 0, 0 | 0% | no trip | 13, all 200 |
| swapout | 8.2 MiB, 309.7 MiB | 2.0% | no trip | 20, all 200, 4.5 to 8.4 s |
| swapin | 51.6 MiB, 110.5 MiB | 0.8% | no trip | 18, all 200, 5.7 to 8.8 s |
| psi | 0, 0 | 55.3% | tripped by PSI at 16.5%, cleared 73 s after the kill, then a 200 | 10 of 80 got 200 |
| thrash | 1,861 MiB, 2,815 MiB | 66.3% | tripped by PSI at 14.9%, cleared 75 s after the kill, then a 200 | 8 of 99 got 200 |

`swapout` and `swapin` passed the old rule's limits (128 MiB out; 32 MiB in, with some out), so the change is what kept the server open: `grade.py`
without `--zram-not-disk` grades these two steps `red-no-trip`. Swap to a real disk is still not shown: the partition's counters have not been seen
to trip the guard outside unit tests.
