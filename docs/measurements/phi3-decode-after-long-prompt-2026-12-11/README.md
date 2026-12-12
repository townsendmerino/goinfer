# Phi-3 mini decode after a 3,900-token prompt, CPU engine, Apple M1 Pro: does the 257 ms reading recur? (2026-12-11)

## Registration

Written 2026-12-11 11:38 PST, before the first cell started. Not changed after it.

**Question.** The record `docs/measurements/ks6-arm64-prompt-tiles-2026-12-04` reads decode right after the 3,900-token prompt on
Phi-3 mini at `q4k` as 180 and 181 ms a token before the aikit tile change (arm A) and 257 and 198 ms after it (arm B), in its only two
pairs, though decode runs the same code in both arms; its notes carry that as unexplained. Does the 257 ms reading recur at goinfer
`a932c0499`? This run does not look for a cause.

**Metric.** The `SPLIT fwd` figure of `TestKS0_attribution`: ms a token over the 24-token decode window that follows the 3,900-token
prompt, every lane together, as the earlier record quoted it (`decode wall` over the same tokens is logged beside it). One generation a
process, `KS0_REPS=1`, `KS0_DECODE=24`, greedy, `GOMAXPROCS` unset, Phi-3-mini-4k-instruct q4 GGUF at `q4k` from the internal SSD,
the CPU engine.

**Design.** Six valid cells, one after another, each a fresh process, from one test binary built from a clean detached worktree at
`a932c0499` (go1.27.5). There is no A arm: the earlier arm-A readings are cited, not re-measured. The cell loads as the earlier record's
arms did: a library `Load` with an empty `KVQuant`, which keeps an f32 CPU cache. The product's `--kv auto` has built an f16 cache
for this model since 2026-12-10, which a library load does not, so the harness copy prints the cache mode each run resolved (the one
change to the test file besides reading `KS0_KV`: `harness/ks0_attribution_test.go.patch`). If the six cells show f32, two extra cells follow at
`KVQuant=auto` (the product's default), labelled as extra: they are not part of the rule.

**Validity.** One exclusive timing-lock window. A cell starts only when the busy gate passes (`harness/gate.py`: AC power, no thermal
warning, every CPU at most 10% busy over 3 s, waiting up to 60 s), the 1-minute load average is at most 4.0, and reclaimable memory
(`hostmem -reclaimable`) is at least the load's fit need plus 2 GiB: 10,150 MiB for the f32 cache (the fit line of a probe load reads
7.91 GiB), 8,610 MiB for the f16 one. A cell that fails any of these is void, listed, never averaged, and the wait goes on. Load and
reclaimable memory are recorded at each start. The window stops when six cells are valid, or 45 minutes after it starts, with whatever is valid.

**Rule.** The reading did **not recur** if all six valid cells read under 225 ms a token. Otherwise (any cell at or above 225 ms, or fewer
than six valid cells with one at or above it) **the gap stays** and the six values are quoted. There is no parked band: 225 ms lies
between arm A's 180 and 181 and arm B's 257, above B's 198.
- If it did not recur, the notes say: "decode right after the 3,900-token prompt read a to b ms a token in six cells at `a932c0499` (f32
  cache), against 257 and 198 in the two earlier arm-B pairs; the 257 reading did not recur, and the earlier gap stays unexplained."
- If it recurred, the notes say: "decode right after the 3,900-token prompt read the six values at `a932c0499`; n of six were at
  or above 225 ms. The gap stays, and it reproduces (or is intermittent, n of six) on this machine."
- If fewer than six cells are valid in the window: the valid values are quoted and the question is not answered.
Neither case claims a cause.

**Cost.** About 1.5 to 2.5 minutes a valid cell (the 3,900-token prompt took 57 s at arm B, plus load, 24 decode tokens and the gate), so
about 12 to 15 minutes for six, 5 more for the two extra cells. Window opens about 11:38 PST, expected finish about 11:58 PST, hard stop 12:25 PST.

## Note, 2026-12-11 12:25 PST: the first window ran no cell

The window opened at 11:38:29 PST and stopped at its registered 12:23:37 PST stop with no valid cell. Every attempt was void: 126
on the memory term (reclaimable memory read 4,250 to 7,900 MiB against the 10,150 MiB the registration requires, with the owner's desktop
applications open; the load average was at most 4.0 each time) and one on the busy gate. The 127 void lines are in `logs/window.log`; no cell
started, so no reading exists from it. The registration above is unchanged: its question, metric, design, validity rule and 225 ms rule
stand. A second window starts when the memory allows: it takes no lock while it waits, polls reclaimable memory and the busy gate about every
15 seconds, and once reclaimable memory reads at least 10,150 MiB takes the exclusive lock and runs the same six cells with the same rules,
the 45 minutes counted from its first cell's start (wait limit 15:30 PST).

## Deviation, 2026-12-11 12:45 PST: the memory term of the validity rule

**What changed.** The registration's validity rule starts a cell only when reclaimable memory is at least 10,150 MiB (the load's fit need,
7.91 GiB with the f32 cache, plus 2 GiB). For this run a cell may start at **7,000 MiB** reclaimable, and a cell during which the host's
pageouts or swapouts rose is void; the registration's other terms (the busy gate, a load average of at most 4.0, six valid cells, the 45
minutes from the first cell's start, the 225 ms rule, the question and the metric) are unchanged. The registered term is still read at every
cell's start and recorded, so the result says which cells met it anyway; if all six do, the run met the registered term and the deviation was
approved but not needed.

**Why.** Reclaimable memory read 4,250 to 7,900 MiB over the first window (see the note above) with the owner's applications open, and no
cell could start. After the owner closed most of them it read about 7,700 MiB. The earlier record's arm-B 3,900-token cell peaked at 6,025
MiB of footprint (6,317,708,256 bytes) and 5,979 MiB resident, so a 7,000 MiB floor leaves about 975 MiB over that peak footprint. The floor
is checked against this run's own readings: if a cell's peak footprint here is above 6,900 MiB the run stops after that cell and says so.

**Approval.** The maintainer approved the deviation on 2026-12-11, for this run only and only for the memory term.

**Paging counters.** Before and after each cell: `sysctl vm.swapusage` (used), and from `vm_stat` the pageouts, swapins, swapouts,
compressions and decompressions. A cell whose pageouts or swapouts rose is void, listed and re-run. Compressions alone do not void a cell:
they are recorded, the result states how many cells had any, and those cells' values are reported separately. The per-cell table is below,
in the result.

**Note, 2026-12-11 13:45 PST, on the paging rule.** The clause "a cell during which pageouts or swapouts rose is void" was added to this
deviation on 2026-12-11 without a measured baseline of how many page-outs a cell of this size produces on
this machine, and that is why it fired on every cell below. The cells are not reclassified after the fact: the result is reported on the
rule as written.

## Result

**The registered condition (six valid cells) was not met: 0 valid of 26. Every cell was void on the pageout clause of the deviation's
paging rule.** The 225 ms rule therefore was not applied to a valid set; what follows are the 26 readings, labelled as readings outside the
registered rule.

**Readings, outside the registered rule** (the table below has each cell):
- **Decode `fwd`, ms a token right after the 3,900-token prompt:** 159.65 to 168.43, median 165.94 over the 26 cells; none was at or above
  225 ms. Decode wall over the same 24 tokens: 166.63 to 175.79, median 173.18. Cell 18, the only one with compressions, read 167.82
  (the other 25: 159.65 to 168.43, median 165.92).
- **First-token time:** 37.0 to 63.2 s. It was 37.0 to 38.2 s in cells 1 to 4 and rose through cell 9 (56.9 s); cells 9 to 26 read 56.2 to
  63.2 s, and the earlier record's arm-B cell read 57.2 s. The rise is not explained here.
- **Peak footprint:** 6,013 to 6,028 MiB (the earlier record's arm-B cell: 6,025 MiB); maximum resident size 6,040 to 6,092 MiB.
- **Reclaimable memory at each cell's start:** 9,606 to 10,431 MiB (median 9,815); five cells (19, 20, 21, 23, 24) met the registered
  10,150 MiB (their `fwd` was 165.25 to 166.78); the other 21 read 159.65 to 168.43. The 7,000 MiB floor was never the binding term: every
  start was above it, and the 56 times a start was held back (before cell 1 and between cells) it was for a one-minute load average above 4.0, not for memory or the busy gate.
- **Load at start:** one-minute load average 1.16 to 4.00 (median 3.71); the busy gate read 1.0 to 9.7% busy over 3 s at each start, on AC
  power, with no thermal warning at any start or at the end.
- **Cache mode:** every run printed `Options.KVQuant="" resolves to f16=false int8=false`, so the cache was f32 (a library load, as in both arms of
  the earlier record). The registration's two extra cells at `KVQuant=auto` (f16) were to follow six valid cells and were not run; the two
  extra `--kv f32` cells planned for the case of a default cache other than f32 do not apply, because the cache was f32 already.
- **Compressions:** 25 cells had none; cell 18 had 198,102 (and 149,166 decompressions, 132 swap-ins, 242 page-outs, swap used 578 to 570
  MiB): it read 167.82 ms `fwd`, inside the other 25's range, and 63.2 s to first token, the longest of the 26.

**Paging, what is and is not established.**
- Established, from `vm_stat` before and after each cell: page-outs rose in every cell, by 8 to 242 pages (median 50; 1,661 in all; a page is 16
  KiB, so 128 KiB to 3.8 MiB a cell, 26 MiB in all); swap-outs were 0 in all 26 cells; swap used was 578 MiB before cell 1 and 570 MiB after
  cell 26 (578 to 570 across cell 18 only); swap-ins rose in 10 cells (3 to 132 pages). The counters read by hand at 12:42 (before window 3)
  and at 13:39 (after it, app reopened) differ in page-outs by 1,661, the sum of the 26 cells' deltas, and are equal in swap-outs
  (`logs/vmstat-readings.txt`): no page-out and no swap-out happened on this machine in that hour outside the cells, including while the
  desktop application was quit and reopened and between cells.
- Not established: what wrote those pages. The counters say when, not who.
- **Baseline with no cell running** (`logs/idle-baseline.tsv`, `harness/idle-baseline.sh`): 21 samples every 15 s from 13:39:14 to 13:44:16
  PST, no cell and nothing of this run alive, the desktop application **open** (16 of its processes; it was **closed** during the run),
  reclaimable memory 7,297 to 7,427 MiB (9,606 to 10,431 during the cells), load 3.06 falling to 0.55. Page-outs: 0 (the counter stayed at
  1,401,469); swap-outs 0; compressions 0; swap-ins +27; decompressions +1,284. Beside it, the cells' median was 50 page-outs in a cell of about
  1.7 minutes. The two conditions differ (the application, the memory), so the baseline shows the machine does not page out when idle
  with the application open, and nothing more.

**Voids and timeline.** First window, 11:38:29 to 12:23:37 PST: no cell (the note above). Second window: replaced before it started a cell. Third window
(`logs/window3.log`): the desktop application was gone at 12:44:05, the lock was taken at 12:44:30, the first cell started 12:44:33 and the
window ended at its 45-minute stop, 13:29:47 PST, after 26 cells; the timing lock is released and no job of this run is left.

**Two sentences for the release notes, for the maintainer to choose between; both are true.**
1. "A registered six-cell rerun of Phi-3 mini decode right after a 3,900-token prompt (`q4k`, CPU engine, f32 KV cache, Apple M1 Pro, 16 GB) at
   `a932c0499` produced no valid cell, so the gap in the 2026-12-04 record (257 and 198 ms a token against 180 and 181) stays as written; 26
   unregistered runs in the same conditions read 160 to 168 ms a token."
2. "In 26 further runs at `a932c0499` (Phi-3 mini `q4k`, CPU engine, f32 KV cache, Apple M1 Pro, 16 GB, 6.0 GiB peak footprint, a few
   page-outs a run and no swap-outs, the machine otherwise idle, one run at a time), decode right after the 3,900-token prompt read 160 to 168 ms a token;
   the 257 ms reading did not recur."

**Decision, 2026-12-11.** The release notes quote the 26 readings with their condition (the second sentence), by the maintainer's decision of 2026-12-11. This record is unchanged by it: its result still leads with the registered condition not being met.

## Per-cell table (all 26 cells, as run)

| cell | start (PST) | load, 1 min | reclaimable MiB | met 10,150 | page-outs | swap-ins | swap-outs | compressions | decode `fwd` ms/tok | decode wall ms/tok | first token s | peak footprint MiB | verdict |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 12:44:33 | 1.16 | 10020 | no | 124 | 0 | 0 | 0 | 166.47 | 173.70 | 37.0 | 6022 | void-paging |
| 2 | 12:45:40 | 3.69 | 10056 | no | 18 | 0 | 0 | 0 | 160.61 | 167.63 | 37.2 | 6024 | void-paging |
| 3 | 12:47:03 | 3.71 | 10065 | no | 141 | 0 | 0 | 0 | 159.77 | 166.73 | 37.3 | 6025 | void-paging |
| 4 | 12:48:46 | 3.21 | 9996 | no | 108 | 3 | 0 | 0 | 159.65 | 166.63 | 38.2 | 6022 | void-paging |
| 5 | 12:50:57 | 3.87 | 9756 | no | 14 | 0 | 0 | 0 | 159.69 | 166.66 | 39.2 | 6014 | void-paging |
| 6 | 12:52:42 | 3.13 | 9826 | no | 52 | 7 | 0 | 0 | 160.10 | 167.10 | 41.1 | 6020 | void-paging |
| 7 | 12:54:28 | 3.62 | 9804 | no | 8 | 120 | 0 | 0 | 162.16 | 169.25 | 45.4 | 6014 | void-paging |
| 8 | 12:55:59 | 3.57 | 9628 | no | 36 | 0 | 0 | 0 | 161.84 | 168.91 | 49.7 | 6021 | void-paging |
| 9 | 12:57:36 | 3.70 | 9756 | no | 37 | 0 | 0 | 0 | 165.95 | 173.19 | 56.9 | 6018 | void-paging |
| 10 | 12:59:21 | 3.73 | 9763 | no | 44 | 23 | 0 | 0 | 168.43 | 175.79 | 56.9 | 6015 | void-paging |
| 11 | 13:01:05 | 3.94 | 9676 | no | 63 | 4 | 0 | 0 | 165.66 | 172.89 | 57.6 | 6028 | void-paging |
| 12 | 13:02:50 | 3.61 | 9738 | no | 101 | 15 | 0 | 0 | 165.79 | 173.04 | 57.3 | 6013 | void-paging |
| 13 | 13:04:34 | 3.73 | 9721 | no | 43 | 0 | 0 | 0 | 167.51 | 174.84 | 56.9 | 6017 | void-paging |
| 14 | 13:06:19 | 3.98 | 9606 | no | 87 | 0 | 0 | 0 | 165.76 | 173.01 | 57.6 | 6026 | void-paging |
| 15 | 13:08:31 | 2.90 | 9737 | no | 28 | 0 | 0 | 0 | 165.90 | 173.15 | 56.8 | 6017 | void-paging |
| 16 | 13:09:56 | 3.97 | 9734 | no | 48 | 0 | 0 | 0 | 166.09 | 173.35 | 56.9 | 6017 | void-paging |
| 17 | 13:11:41 | 3.84 | 9617 | no | 63 | 0 | 0 | 0 | 165.98 | 173.24 | 57.5 | 6028 | void-paging |
| 18 | 13:13:26 | 3.64 | 9716 | no | 242 | 132 | 0 | 198102 | 167.82 | 175.14 | 63.2 | 6016 | void-paging |
| 19 | 13:15:53 | 3.89 | 10431 | yes | 74 | 0 | 0 | 0 | 165.25 | 172.48 | 56.3 | 6022 | void-paging |
| 20 | 13:17:38 | 3.57 | 10393 | yes | 58 | 8 | 0 | 0 | 165.99 | 173.25 | 56.4 | 6020 | void-paging |
| 21 | 13:19:21 | 4.00 | 10292 | yes | 34 | 0 | 0 | 0 | 166.57 | 173.84 | 56.3 | 6021 | void-paging |
| 22 | 13:21:04 | 3.89 | 10132 | no | 32 | 0 | 0 | 0 | 166.37 | 173.63 | 56.2 | 6023 | void-paging |
| 23 | 13:22:47 | 3.34 | 10255 | yes | 18 | 0 | 0 | 0 | 166.62 | 173.91 | 56.2 | 6022 | void-paging |
| 24 | 13:24:31 | 3.70 | 10253 | yes | 33 | 4 | 0 | 0 | 166.78 | 174.07 | 56.9 | 6019 | void-paging |
| 25 | 13:26:50 | 3.77 | 10095 | no | 84 | 4 | 0 | 0 | 166.15 | 173.40 | 58.6 | 6025 | void-paging |
| 26 | 13:28:44 | 3.85 | 10013 | no | 71 | 0 | 0 | 0 | 165.92 | 173.16 | 56.2 | 6020 | void-paging |

## Provenance

Apple M1 Pro (6 performance and 2 efficiency cores), 16 GB, macOS 26.7.3, AC power, 2026-12-11 (11:38 to 13:45 PST). goinfer `a932c0499`, a clean
detached worktree; the test binary was built with go1.27.5 and `-tags goinfer_testhooks` from that tree with the one test file replaced by
`harness/ks0_attribution_test.go.txt` (the patch, `harness/ks0_attribution_test.go.patch`, reads `KS0_KV` and prints the resolved cache mode;
nothing else). The checkpoint is `Phi-3-mini-4k-instruct-q4.gguf`, in the folder `phi3-mini-4k-gguf` of the models folder on the internal SSD, loaded at `q4k`.
Each cell is a fresh process of `TestKS0_attribution` with `KS0_DEPTHS=3900 KS0_DECODE=24 KS0_REPS=1 GOINFER_DECODE_TIMING=1`, run under
`/usr/bin/time -l`. The exclusive timing lock was held for the whole of the second and third windows' cells.

**Files.** `harness/window.sh` (first window), `harness/window2.sh` and `window2-inner.sh` (never ran a cell; status-message strings in `window2.sh` were reworded after the run, and no other script was touched), `harness/window3.sh` and
`window3-inner.sh` (the run), `harness/run-night.sh` (a night form of the first window; no log of it exists), `harness/gate.py` (the earlier record's busy gate, unchanged), `harness/status.py`, `harness/idle-baseline.sh`; `harness/ks0_attribution_test.go.txt` (the test file the binary was built with, kept with a `.txt` suffix so the Go tools do not build it here) and `harness/ks0_attribution_test.go.patch` (its difference from the tree's); `logs/counters.tsv` (every cell's counters and readings), `logs/table.md` (the per-cell table above), `logs/w3-cell-N-main.raw` (each
cell's full output), `logs/window.log`, `logs/window2.log`, `logs/window3.log`, `logs/idle-baseline.tsv`, `logs/vmstat-readings.txt`. The scripts are kept as written;
`harness/run-night.sh` carries absolute paths of the machine they ran on, and so does one line of each cell's raw output. Two build products are left out of the record: the
39 MB test binary, `ks0-decoder.test`, built as above: the `decoder` package of the `a932c0499` tree with go1.27.5 and `-tags goinfer_testhooks`
(both in the binary's build information), with `decoder/ks0_attribution_test.go` replaced by the kept `harness/ks0_attribution_test.go.txt`; the exact
build command was not recorded. And `hostmem`, built from `cmd/hostmem` at `a932c0499` with go1.27.5, an unmodified tree (its build information).
