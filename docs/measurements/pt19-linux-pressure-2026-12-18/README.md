# PT19 on Linux: the serving pressure guard under real memory pressure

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
