# The memory guards: what they read, and how to change one

Read this before changing the fit guard's available-memory reading, the swap guard, or the void rule's memory terms. A
threshold change also needs the maintainer's word (`CLAUDE.md`, "A change to any guard threshold").

## Four rules

The swap guard was redesigned several times between September and December 2026, and most redesigns fixed one direction
by breaking the other. These are what those rounds had in common.

1. **Trip on harm happening now, not on how much has built up.** Compressed bytes and swap-used stay high for hours after
   the cause is gone. A figure like that may trip on its *growth*; it may not trip on its level.
2. **Anything that can trip must be able to clear while the server is idle.** A serving guard refuses requests while
   tripped, so nothing touches the pages that tripped it. If clearing needs those pages to move, the 503 is permanent.
   The same rule from the other side: a state that does not trip by itself (macOS WARN) must not hold a trip.
3. **Unknown is not healthy.** A failed probe, a signal that answered before and does not now, and the time between two
   polls that were far apart are none of them calm.
4. **Every guard change needs a case where it must not trip and a case where it must.** A new serving incident is closed
   by adding its row to `internal/guard/swapguard/incidents_test.go:TestServingGuardIncidents`; a load-time one, to
   `internal/guard/swapguard/pressure_test.go:TestLoadPressure_perOS`.

## What each signal measures

| signal | what it is | the trap |
|---|---|---|
| macOS `kern.memorystatus_level` | free percentage, counting **active** app memory as available | read 13 GiB available on a 16 GiB Mac with 4 GiB reclaimable. Context only, never a budget |
| macOS `task_vm_info.compressed` | a process's pages in the compressor, at their **uncompressed** size, in RAM or on disk | reached 4.3 GiB with zero disk swap and normal pressure. Never a tripwire |
| macOS `kern.memorystatus_vm_pressure_level` | 1 normal, 2 warn, 4 critical | WARN can last for hours because of other apps |
| macOS `vm.compressor.swapper.swap{in,out}s_pressure` | disk swap I/O attributed to memory pressure, system-wide | narrower than all swap I/O: fine for the guard, wrong for voiding a benchmark |
| macOS `vm_statistics64` swapins/swapouts | all disk swap I/O, system-wide | recorded beside a timed cell; it voids nothing, because it does not say whose pages moved |
| macOS `task_vm_info.ledger_swapins` | what one process has read back from disk swap since it started, a page at a time; a page that was only compressed is not counted | what the void rule reads. Pages swapped out and not touched since are not in it, so 0 means nothing came back from disk, not that nothing is there |
| Linux `VmSwap` | a process's swapped pages, and what the void rule reads | includes zram at **uncompressed** size, so on a zram-only box it is compressed RAM, not disk |
| Linux `SwapTotal - SwapFree` | swap in use, system-wide | a level, and other processes move it. systemd-oomd kills at 90%, so a nearly full device that is still filling matters; a nearly full idle one does not |
| Linux `pswpin`/`pswpout` | pages read from and written to any swap device, system-wide | counts zram, which is RAM, even when a disk partition is also present, so with zram active the guard reads each swap partition's own counters (`/sys/class/block/<partition>/stat`) instead. Leaves out pages held in zswap and zero pages, which still take up swap space |
| Linux PSI `memory.pressure` | share of time tasks stalled on memory | a stall confined to one cgroup need not show in `/proc/pressure/memory`; read the cgroup and its ancestors too |

## What trips

Serving, both systems: critical pressure (on Linux, PSI some >= 25% or full >= 10%); disk swap-out over 128 MiB in 10 s;
disk swap-in over 32 MiB in 10 s, but only with some swap-out in the same 10 s or the kernel reporting WARN or above;
WARN with over 64 MiB of swap I/O; a swap device at least 85% full that has grown by more than 64 MiB; system disk swap
up 4,096 MB over its baseline, or `GOINFER_SWAP_GUARD` MB when that is set. On Linux, swap to zram is not disk swap in any of these. It clears after 30 s with none of it
happening, and the swap then in use becomes the new baseline. Calm needs no swap-out and no swap growth over 64 MiB in
the window, and no swap-in that would trip: over 32 MiB in 10 s, at WARN or above.

Swap-in alone does not trip serving because it does not say whose pages are coming back: after a memory hog exits, other
processes read their own pages back from swap at normal pressure with swap-out flat, and a guard that trips on that, or
stays shut while it trickles on, refuses every request while nothing is short of memory (the 2026-12-17 run in
`docs/measurements/pt19-mac-thrash-2026-12-17/`: +48.1 MiB of swap-in in 10 s, 98 s after the hog was killed). What that
gives up: a slowdown that is purely swap-in, at normal pressure, with nothing being written to swap, no longer trips
serving. Nor does swap-in under the limit hold a trip, even at WARN, which on macOS can last for hours because of other
apps. What that gives up: serving can resume while memory is still tight, and then trip again. The load guard still trips
on swap-in alone.

Zram beside a disk partition (Linux, serving): the I/O-rate trips read the partitions' own counters and the 4,096 MB trip their own use, so
another process that swaps to zram no longer closes a healthy server
(`docs/measurements/pt19-linux-pressure-2026-12-18/README.md`, finding 1). What that gives up: thrash on zram is caught by PSI alone, 5 s later than
by swap-out in that run's readings. The nearly-full trip still counts all swap, and so does the swap growth that breaks calm. Where a partition cannot
be told apart (a swap file beside zram, or a disk that keeps no I/O statistics) the I/O rates still count zram. The startup line names the device when
they are separated.

Loading (the load itself and the sidecar build before it), polled every 500 ms, no recovery:

- **macOS:** the same pressure and I/O-rate trips, and the same system disk swap limit. macOS does not say how much of a
  process is on disk: `task_vm_info.compressed` is not a substitute, and `ledger_swapins` counts only what came back.
- **Linux with disk swap:** the process's own `VmSwap` (with descendants) up 512 MB, or `GOINFER_SWAP_GUARD` MB; critical
  PSI, judged from the stall totals counted since the guard armed; system swap up 4,096 MB as a backstop. No system-wide I/O-rate trip: other processes drive those counters. Where
  `VmSwap` cannot be read, system swap at the 512 MB threshold.
- **Linux with zram only:** critical PSI (judged as above), and the full-and-filling trip.

On Linux the load guard does not read the kernel's avg10. It differences the PSI `total` counters (system-wide and the
process's cgroup) over the last 30 s, never reaching back past the reading taken when it armed, and applies avg10's
critical thresholds (some 25%, full 10%) to that share, so a trip needs 3 s of full stall (or 7.5 s of some) within 30 s.
Stall from before the guard armed, such as the load's own page-cache pre-read, cannot trip it, and neither can a burst of
a second or two during the build: the 26B's pinned allocation stalled 1.8 s with nothing swapped. Stall that continues
still trips within the window, and the swap trips are the guard's direct measure of swap
(`docs/measurements/pt21-pressure-guard-26b-load-2026-12-16/README.md`). Without totals it falls back to avg10. The serving
guard reads avg10.

## What has not been shown

As of 2026-12-18:

- Linux, not reached under load: swap to a real disk, the 4,096 MB system swap trip, the 85%-full-and-filling trip, the zram-only path, and
  any trip of the load guard.
- The Metal working-set reserve proposed in the redesign record is not implemented.

Shown on 2026-12-18: under real disk thrash on macOS (an M1 Pro, 16 GB, one model, pressure at WARN) the serving guard tripped within
seconds, with the `_pressure` counters past its limits, and cleared by itself. It also resumed and tripped again twice while the memory hog was
still running. The critical-pressure and system-swap trips were not reached (`docs/measurements/pt19-mac-thrash-2026-12-17/README.md`).

Shown on 2026-12-18 on Linux (a Ryzen 9 5900XT, 64 GB, one 1.5B model on the CPU, the server and a memory hog in one capped cgroup, zram beside
an idle disk partition): the serving guard tripped on each of PSI, swap-out and swap-in, the PSI trip on an ancestor cgroup's reading. Each trip
cleared by itself after about 30 s of calm and the next request got a 200; with no hog, or one that fitted, there was no trip. All of that swap went to
zram, so the I/O-rate trips were shown on RAM-backed swap, not on disk
(`docs/measurements/pt19-linux-pressure-2026-12-18/README.md`, which also records two findings: a neighbour's swapping to
zram closed a healthy server, since fixed and shown fixed in its run 3 ("What trips"), and a server slowed about 8x read only 6.9% PSI, not acted on).

## History

| date | change | record |
|---|---|---|
| 2026-09-22 | tripwire on system swap-used | `docs/measurements/swap-tripwire-2026-09-22.md` |
| 2026-10-17 | Linux: the server's own `VmSwap`, system swap as a 4,096 MB backstop, because other processes' swap tripped it | `docs/env-vars.md` |
| 2026-10-18 | re-baseline after a runtime load, because the load's swap held the gate shut | `docs/measurements/c3-logs-reading-2026-10-18.md` |
| 2026-11-18 | macOS: the server's compressed pages, because other apps' swap tripped it | `docs/measurements/hostmem-available-2026-10/README.md` |
| 2026-12-15 | pressure and I/O rates, because compressed pages and zram `VmSwap` tripped with no disk swap and never cleared | `docs/measurements/memory-guard-redesign-2026-12/README.md` |
| 2026-12-15 | Linux loads back on per-process `VmSwap`; level-based trips made growth-based; unknown readings stop clearing a trip | this page |
| 2026-12-18 | serving: swap-in trips, and holds a trip, only with swap-out in the same window or at WARN or above, because other processes reading their pages back tripped it at normal pressure | `docs/measurements/pt19-mac-thrash-2026-12-17/` |
| 2026-12-18 | serving: swap-in holds a trip only over its trip limit, because a trickle at WARN could keep the server refusing for as long as other apps held WARN | this page |
| 2026-12-18 | Linux serving: zram traffic is not disk swap when a disk partition is also present, because a neighbour's swap to zram closed a healthy server | `docs/measurements/pt19-linux-pressure-2026-12-18/README.md` |
