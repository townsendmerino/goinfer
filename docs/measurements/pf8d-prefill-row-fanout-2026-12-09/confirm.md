# PF8d: a confirmation of the slow arm64 cell

<!-- citations-at: 3bc142bfd -->

**Status: registered on 2026-12-09, before the run. Nothing below "Rule" is a result yet.**

## Rule, written before the run

**Question.** On the Apple M1 Pro, is the row fan-out slower than the base on the 1.5B at 3,900 tokens? The laptop's
window (`README.md`) read that cell at 0.830×, 0 of 4 pairs, while the base's own time moved inside the cell; a recheck
that was not registered read the two builds level.

**Arms.** The window's two binaries, unchanged: the base at `2be2205f9` (`dec-base.test`) and the row fan-out at
`3bc142bfd` (`dec-final.test`); the log prints their sha256. One cell, Qwen2.5-Coder-1.5B at 3,900 tokens, with the
window's harness and readings: a process loads, warms up, runs one untimed pass, then times three first-token passes,
and its reading is the median of the three.

**Design.** A F F A three times (`A1 F1 F2 A2 A3 F3 F4 A4 A5 F5 F6 A6`): 12 processes, and the i-th base process is
matched with the i-th new one for 6 pairs. A pair's ratio is base over new. AC power, the laptop's exclusive timing
lock, and the window's void rule at every process's start (PF8c's `cell.sh`: the idle gate, `repotool void-rule`, zero
swap growth). A void process voids the run of twelve, which runs again whole, once. The CPU seconds of each pass are
printed beside its time (`confirm.sh`, `confirm.py`).

**Steadiness, on the control arm only.** If the six base processes' readings span more than 1.15× (largest over
smallest), the run is not steady and decides nothing.

| outcome | condition | what it means |
|---|---|---|
| not slower | the median pair ratio is 0.98 or more, and at most one pair is under 0.95 | the window's 0.830× was the machine. The merge stands on arm64, and the record keeps saying the 18-of-20 bar was not met there |
| slower | five or six pairs are under 0.97 | a pull request that keeps the row operations serial on arm64 at that shape goes to the maintainer, without auto-merge |
| undecided | anything else | said so; no code change |
| not steady | the base span is over 1.15× | said so; no code change |

**Stopping rule.** One run. It is not repeated because of how it reads.

**Cost.** About 25 minutes. The log opens and closes with its wall-clock time, and names any process using more than
half a core at launch.
