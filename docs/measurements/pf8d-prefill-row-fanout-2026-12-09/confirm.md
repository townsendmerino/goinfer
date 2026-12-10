# PF8d: a confirmation of the slow arm64 cell

<!-- citations-at: 3bc142bfd -->

**Status: ran on 2026-12-09, 21:37 to 22:10 PST. Outcome: not steady. The base arm's six readings span 1.402×
(over the 1.15× limit), so the run decides nothing and no code changes. The rule was written and pushed before the run.**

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

## Result

21:37:34 to 22:10:55 PST, AC power, the laptop's exclusive timing lock. At launch the 1-minute load average was 3.22
and no process used more than half a core. 12 processes, 12 valid by the void rule, none void, no rerun; at start the
load average was 3.0 to 4.0 against the cap of 4.0, and a process waited 29 to 123 s for the idle gate. Log:
`arm64/confirm.log`; table by `confirm.py arm64/confirm.log`.

| process | first-token ms | CPU s a pass | reading (median), ms |
|---|---|---|---|
| A1 | 25382, 28146, 25781 | 160.0, 163.4, 163.1 | 25781.2 |
| F1 | 27491, 25097, 24964 | 165.8, 168.9, 168.6 | 25096.7 |
| F2 | 26221, 25362, 37091 | 171.7, 167.5, 142.6 | 26221.0 |
| A2 | 25916, 26673, 36444 | 165.9, 162.8, 154.5 | 26672.8 |
| A3 | 21779, 20616, 20493 | 140.1, 136.3, 135.3 | 20616.1 |
| F3 | 19627, 19294, 19106 | 124.2, 122.6, 122.3 | 19293.9 |
| F4 | 18802, 18561, 18674 | 128.3, 126.9, 127.1 | 18674.0 |
| A4 | 19024, 18615, 21611 | 112.0, 113.9, 115.8 | 19023.6 |
| A5 | 21328, 21091, 20572 | 137.4, 131.8, 132.4 | 21090.8 |
| F5 | 18026, 17715, 17932 | 122.9, 118.1, 116.0 | 17932.1 |
| F6 | 18015, 17942, 18847 | 115.5, 116.2, 117.6 | 18014.8 |
| A6 | 21673, 21371, 20986 | 126.8, 127.2, 133.7 | 21371.0 |

pairs (base over new): 1.027, 1.017, 1.069, 1.019, 1.176, 1.186; median 1.048
pairs under 0.95: 0; under 0.97: 0
base span: 1.402 (largest over smallest of the six base readings, 19023.6 to 26672.8 ms)
**Outcome: not steady.** The base span is over 1.15×, so the run decides nothing.

**Other work on the machine during the run.** From about 21:59:30 to 22:02:30 PST another task on the same laptop
moved goinfer's aikit pin: it ran `go get`, `go mod tidy`, one package's tests and a `go build`. It did not take the
timing lock, so each process's start gate was the only guard. It overlapped process A4 (21:59:48 to 22:01:23) and ended
within a minute of A5's start (22:02:43). It does not change the outcome. The base span is set by A2 (26,673 ms, at
21:47) against A4 (19,024 ms), and A4 is the fast reading. A5's 21,091 ms, and so its pair with F5 (1.176), may be
inflated by it.

**Reading, which decides nothing under the rule.** The machine's speed moved by about 40% over the half hour. The
first four processes read 25 to 27 s at about 160 to 170 CPU seconds a pass, and the last eight read 18 to 21 s at 112
to 140. Between those two states no base process is matched with a new one that ran in the other state, and every
one of the six pairs reads the new build faster (1.017 to 1.186, median 1.048, none under 0.97). Nothing here repeats
the window's 0.830×. On this machine, at this shape, the same work's CPU time moved by as much as the effect being
asked about, so no further run on it is planned by this record.

As registered: the merge stands; no code change; the record keeps saying the 18-of-20 bar was not met on arm64.
