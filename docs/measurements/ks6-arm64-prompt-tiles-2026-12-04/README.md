# arm64 prompt tiles for Q4_K and per-32 int8 weights, Apple M1 Pro (2026-12-04)

**Question:** do four-row by two-column NEON tiles (aikit `ks6-arm64-prompt-tiles`, `34681dc`) speed phi3-mini's prompt at `q4k` on arm64? The
prompt's matrix products used to call a one-row dot for every (row, column). Ship rule: aikit's (bit-identical, at least 9 of 10 timed pairs
faster, memory not higher, replaces code), with the bands, kill line and checks registered before the code and the timing.

**Provenance.** Apple M1 Pro (6 performance + 2 efficiency cores), 16 GB, AC power, no thermal warning. 2026-12-04, 21:29:28 to 21:50:41 PST, the
machine's exclusive timing lock. Every cell started at or under 10% busy over 3 s (4.8 to 8.7%). A = aikit v1.86.1 (`0d9d86a`), B = `34681dc`. goinfer
`b70b4a67d`, `TestKS0_attribution`, one process an arm, built with go1.27.4. Phi-3-mini-4k-instruct q4 GGUF at `q4k` from `~/models` on the internal
SSD. Greedy.

## Result

| | A | B | A / B | pairs |
|---|---:|---:|---|---|
| Q4_K matmul, one core, M = 512 (gate+up shape) | 12.2 GMAC/s | 91.5 | 7.47x | 4 of 4 |
| per-32 int8 matmul, one core, M = 512 (q/k/v shape) | 15.9 GMAC/s | 136.8 | 8.60x | 4 of 4 |
| phi3-mini first token, 128 tokens | 6.05 s | 1.02 s | 5.92x | 10 of 10 |
| phi3-mini first token, 512 tokens | 24.76 s | 4.33 s | 5.75x | 10 of 10 |
| phi3-mini first token, 3,900 tokens | 215.5 s | 57.2 s | 3.77x | 2 of 2 |
| decode at 128 / 512, ms a token | 76.2 / 85.0 | 72.2 / 80.4 | 0.999 / 1.001 (median pair) | |
| maximum resident size, 512 / 3,900 | 4,987 / 6,065 MiB | 4,986 / 5,979 | 1.000 / 1.015 | |
| peak footprint, 512 | 3,186 MiB | 3,271 | 0.973 | B higher in 10 of 10 |

- **Bits:** both matmuls equal the scalar oracles bit for bit (aikit `TestQ4KTile_matmulBitIdentical`, `TestI8Tile_matmulBitIdentical`), and goinfer's 76
  arm64 kernel fingerprints match with the branch linked.
- **Not explained:** decode right after the 3,900-token prompt read 180/181 ms a token in A and 257/198 in B, every lane together, though decode runs the
  same M = 1 code in both arms. Peak footprint is 85 MiB higher at 512 tokens while maximum resident size is level, and the new code's scratch is
  4·K bytes. Neither is tested here. A rerun at `a932c0499`
  ([`phi3-decode-after-long-prompt-2026-12-11`](../phi3-decode-after-long-prompt-2026-12-11/README.md)) read that decode at 160 to 168
  ms a token in 26 runs, none of them valid under its registered rule; the 257 ms reading did not recur in them. A registered night window with both arms
  (2026-12-12, the result at the end of this record) had no valid cell either, and concludes nothing.

**Files.** `window.sh` ran it, `gate.py` is the busy gate, `t4_kill_bench_test.go.txt` is the kill arm's benchmark (built into both arms with
`go test -overlay`), `grade.py` grades it (`grade.txt`), `kill.txt` and `window.log.gz` are the raw output.

## Registration, 2026-12-12: a night window for decode after the 3,900-token prompt (PT7)

Written 2026-12-12 18:20 PST, before the first cell. It changes no code, default or threshold; its number may be quoted under "Not explained".

**Question.** Is decode right after the 3,900-token prompt slower in arm B than in arm A (257 and 198 against 180 and 181 ms a token in this
record's two pairs)? The rerun of 2026-12-11 (`docs/measurements/phi3-decode-after-long-prompt-2026-12-11/README.md`) had one arm and no valid
cell of 26. This run looks for no cause, and does not test the 85 MiB footprint reading at 512 tokens (its cells are at 3,900 only).

**Metric.** `SPLIT fwd` of `TestKS0_attribution`, ms a token over the 24 decode tokens after the 3,900-token prompt, one fresh process a cell,
`KS0_REPS=1`, greedy, `GOMAXPROCS` unset, the CPU engine, f32 cache, Phi-3-mini-4k-instruct q4 GGUF at `q4k` from the internal SSD.

**Arms.** No build: the test binaries of the two earlier runs, pinned by sha256 in `run-pt7-window.sh`. A and B are this record's arms (goinfer
`b70b4a67d`, go1.27.4; A links aikit v1.86.1, sha256 `b7fe888b…`; B links the tile branch, `34681dc` by this record, sha256 `29788ee6…`; the
binaries carry no commit stamp). T is the 2026-12-11 cell (goinfer `a932c0499`, whose Go code equals v0.27.0's; sha256 `315819fb…`).

**Design.** One night window on the Apple M1 Pro, 16 GB, desktop applications closed, under the night queue's exclusive timing lock. Blocks
alternate A B T and T B A. A pair is the A and B cells of one block, and it is valid when both are. The window stops at six valid pairs, after
12 blocks, or when 150 minutes have passed since the first cell's start (no cell starts after that), whichever is first.

**Validity, unchanged from 2026-12-11.** A cell starts only on AC power, when the busy gate passes (`gate.py`), the 1-minute load average is at
most 4.0 and reclaimable memory is at least 10,150 MiB (the registered term, not the 7,000 MiB of that day's deviation). A cell during which
the host's page-outs or swap-outs rose is void (that deviation's clause, as written). A cell whose load prints a capped context or no result is
void. Void cells are listed with their readings, never averaged; a void cell voids its pair, which is re-run as a new block. Before any cell
each binary's own plan is read on a 128-token prompt: a refusal or a capped context ends the attempt with nothing measured, and the queue
retries it. By day on 2026-12-12, applications open, the plan refused (7.91 GiB needed, 8.31 GiB available, budget 5.82 GiB).

**Rule** (`grade-pt7.py`), on the pairs' B / A:
- six valid pairs, B slower in at least five and the median B / A at least 1.10: **the gap reproduces**;
- six valid pairs and the median within 0.95 to 1.05: **no difference shown**, and "Not explained" says so with the six differences;
- six valid pairs, anything else: **parked**, the values quoted;
- fewer than six valid pairs: **not answered**, the valid values quoted; no valid cell at all: **the window was not valid, nothing concluded**.
- T: the 2026-12-11 rule unchanged, on its first six valid cells (all under 225 ms a token: the 257 ms reading did not recur at that commit).

**Cost.** A block is about 8 minutes (A 224 s by this record, B 73 s and T about 60 s by a day smoke cell and the 2026-12-11 cells, plus gate
waits): about 47 minutes for six valid blocks, about 95 for 12, at most 175 with the waits.

## Result, 2026-12-13: the PT7 night window was not valid; nothing is concluded

**The window was not valid: no valid pair and no valid T cell, so nothing is concluded about A against B or about T.** The grade line
(`grade-pt7.py`, `logs-pt7-2026-12-12/grade.txt`) reads `PT7 GRADE WINDOW NOT VALID: no valid pair and no valid T cell; nothing concluded`.
The gap under "Not explained" stays as written. The registration above is unchanged, and no cell is reclassified after the fact.

**Provenance.** Apple M1 Pro, 16 GB, AC power. The night queue's runner started `run-pt7-window.sh` at 22:01:33 PST on 2026-12-12 from a clean
tree at `52ffcba44`, and it ended at 00:32:04 PST on 2026-12-13 with exit 0. The three test binaries and `hostmem` passed the script's sha256
check, so the arms are the registered ones (A `b7fe888b…`, B `29788ee6…`, T `315819fb…`). The owner's desktop applications had been closed
for the window: reclaimable memory read 10,153 MiB at the script's start, against 4,631 MiB at a day attempt at 18:15 PST that was refused
before any cell. The script still counted 5 processes started from the applications folder and did not record which. Swap used was
868 MiB at the start. No thermal warning was recorded at the end.

**The plan check, before any cell.** All three binaries passed on the 128-token prompt and none printed a capped context, so the context was the
full 4,096 tokens in each arm; no cell's output prints a cap either. The banner (arms A and T; arm B read 12.95 GiB available, a budget of
9.07 GiB and 87%): `decoder: fit is tight — Phi-3-mini-4k-instruct-q4.gguf needs ~2.64 GiB resident at quant q4k + 3.02 GiB KV + 2.23 GiB
reading the checkpoint (the .gguf pages the build holds mapped at once) + 0.03 GiB heap beside it = 7.91 GiB; this machine currently has
12.79 GiB of memory available (budget 8.95 GiB = 70% of that) (88% of budget).`

**The six cells, all void, listed and not averaged.** These are readings outside the registered rule, not a result. Each cell met every start
term (AC power; the busy gate at 3.4 to 4.6% busy over 3 s; the load average; the registered 10,150 MiB) and each passed its test; each is void
because the host's page-out counter rose while it ran.

| cell | block | arm | start (PST) | verdict | decode `fwd` ms/tok | first token s | page-outs | swap-outs | reclaimable MiB at start | load, 1 min |
|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | A | 22:01:52 | void-paging | 179.76 | 216.6 | +177 | +0 | 10,204 | 2.50 |
| 2 | 1 | B | 22:06:35 | void-paging | 180.51 | 56.7 | +98 | +0 | 10,253 | 3.75 |
| 3 | 1 | T | 22:08:19 | void-paging | 160.90 | 37.1 | +17 | +0 | 10,253 | 3.77 |
| 4 | 2 | T | 22:10:01 | void-paging | 160.79 | 37.0 | +32 | +0 | 10,214 | 3.80 |
| 5 | 2 | B | 22:11:24 | void-paging | 180.28 | 56.9 | +47 | +0 | 10,216 | 3.48 |
| 6 | 2 | A | 22:13:08 | void-paging | 187.05 | 258.1 | +315 | +0 | 10,203 | 3.48 |

Other counters (`logs-pt7-2026-12-12/counters.tsv`): swap-ins rose in the two A cells (+93 and +570 pages) and in no other; compressions rose
in cell 1 only (+471); swap used was 868 MiB before and after every cell but cell 6 (868 to 860); peak footprint was 6,015 to 6,036 MiB. The 12
times a start was held between cells 1 and 6, the load average was above 4.0 in all 12 and reclaimable memory was also under 10,150 MiB in 2.

**Why cell 7 never started.** Cell 6 ended at about 22:17:34. From then to the no-start time (00:31:52, 150 minutes after the first cell's
start) the script held the start of cell 7, the A cell of block 3, and stopped at 00:32:03 without running it. The memory term held it:
reclaimable memory was under the registered 10,150 MiB at every one of the 365 checks that reached the load and memory terms, 9,581 MiB at
the first (22:17:37), at most 9,718 MiB (22:18:52), and falling through the wait to a low of 7,357 MiB (00:30:52; 7,489 MiB at the last
check, 00:31:48). The load average was also above 4.0 at 7 of those checks (the first four, to 8.94, and three at 23:45); it was at most
3.67 at the other 358, where memory alone held the start. The busy gate refused 10 more times between
23:43 and 00:10 (13.4 to 19.0% busy). What took the memory is not recorded: the script reads the figure, not its owner.

**Both runs together, as an observation about the instrument on this machine.** With the 26 cells of 2026-12-11
([`phi3-decode-after-long-prompt-2026-12-11`](../phi3-decode-after-long-prompt-2026-12-11/README.md)), 32 of 32 cells of this size are void
on the page-out clause, all with the owner's desktop applications closed: page-outs rose in every cell (by 8 to 242 pages there, 17 to 315
here; a page is 16 KiB) and swap-outs in none. On this machine the clause as written has not passed one cell of a 6.0 GiB load in two
registered runs. That is a statement about the clause and the machine, and it does not make the 32 readings valid.

**What is not shown.**
- Nothing about A against B: there is no valid pair, the four A and B readings above are two void pairs, and no B / A is computed from them.
- Nothing about T under the 225 ms rule: it needs six valid cells and there are none.
- No cause for the 257 ms reading of 2026-12-04, and no statement that it did or did not recur in arm B.
- Nothing about the 85 MiB footprint reading at 512 tokens (not tested, as registered).
- What wrote the pages out in each cell, and why reclaimable memory fell after cell 6.

**What follows.** A further window as registered is not planned. Any change to the void rule would be registered before data; that is a
maintainer decision, and it has not been made.

**Files.** `logs-pt7-2026-12-12/window.log` (the script's whole output; the home-directory prefix of the log folder is shortened to `~`
in its first and last lines, and nothing else is changed), `logs-pt7-2026-12-12/counters.tsv` (every cell's counters and readings) and
`logs-pt7-2026-12-12/grade.txt` (the grader's output). The per-cell and plan raw outputs are not committed; the lines the script reads from
them are in `window.log`.

## Amendment, 2026-12-13: the void rule of the PT7 window

Written 2026-12-13, before any further cell. **Decided by the maintainer on 2026-12-13:** the void clause below replaces the page-out clause
for one more window, and no third; the reason is that the old clause voided all 32 cells of two runs on a host-wide counter that cannot say
whose pages moved and that moves when a load of this size merely runs, while on macOS this process's memory can leave RAM only through the
compressor, which its own `compressed` figure reads. No code, default, guard or start term changes. The shape follows the timed-run skill
(`.claude/skills/timed-run/SKILL.md` § "Testing tiers: the smallest test that answers": never-swap gates read the test process, system-wide
swap is context) and `docs/measurements/cold-user-protocol.md` § "Protocol amendments, after the run of 2026-12-12" (first item).

**The clause.** A cell is void if (a) the test process's own `compressed` or `compressed_peak` (`task_info` `TASK_VM_INFO`, the pinned
`hostmem -pid`), read once a second from its start to its exit, is above 0 in any sample (`void-compressed`), or (b) the host's Swapouts
counter (`vm_stat`) is higher after the cell than before (`void-swapout`). A failed read while the process is alive, or fewer samples than
its seconds of life minus 2, is `void-unread`. The host's page-outs, swap-ins, compressions, decompressions and swap used are recorded for
every cell as context and void nothing. The capped-context and no-result terms stand. The whole process is read, not the 24 timed tokens,
because the pinned binaries print nothing when decode starts; its life contains the decode, so the clause is stricter than the question.
Not seen: compression in the last second before exit, after the last sample (`compressed_peak` covers the gaps between samples; the host
Compressions delta beside it bounds the rest).

**The 32 cells already run stay void;** none is regraded and no B / A is computed. Term (b) can be read for all 32 (swap-outs +0 in each).
Term (a) was read for none; the host Compressions delta stands in only where it is +0 (30 cells), and for the two where it rose (cell 1 of
2026-12-12, cell 18 of 2026-12-11) the clause cannot be evaluated.

**Harness.** `run-pt7-window2.sh` (`run-pt7-window.sh` stays as run): `cell()` starts the binary under `/usr/bin/time` in the background and
`pt7-cell.py sample` reads the child's `hostmem -pid` once a second into `cell-<n>-<arm>.task.tsv`; the verdict is `pt7-cell.py`'s `verdict()`,
a function of the cell's numbers, whose every branch is checked by `pt7-cell.py selftest` (run by the script before any cell); `counters.tsv`
and the RESULT line add the samples, seconds watched, failed reads and the two largest process figures. `grade-pt7.py --window2` adds the two
process figures to each cell line; its rule still reads only `verdict == "valid"`.

**Planted checks** (`check-pt7-window2.sh`, outputs in `logs-pt7-amendment-2026-12-13/`): green, a fresh 64 MiB stand-in process reads
compressed 0 in 8 of 8 samples and grades `valid`; red (a), a long-lived process of the same user whose own `compressed` was above 0 grades
`void-compressed`; red (b), the same numbers with host swap-outs +1 grade `void-swapout`. **What they do not prove:** that compression
inside a real cell is caught in time; no cell was put under memory pressure. One reading on a real test process exists: by day, desktop
applications open, arm B's own 128-token plan process read `compressed` up to 2,048,671,744 bytes within 3 s of its load (7 samples,
`checks-2-plan-B.task.tsv`; a capped context, so not a cell). That run's `want valid` line was the check script's wrong expectation for a day
reading; the line is now printed as `OBSERVED`. The day smoke B cell did not run: the script refused on battery power before any cell
(`smoke-window.log`), so the night's first cell is the harness's first full cell.

**Start gate, unchanged** at 10,150 MiB reclaimable. The fit line names the applications whose processes it counts, and at each held start
the script records the five largest processes by memory, then every 5 minutes (recording only). **Stopping rule, one term added:** the window
ends when one start has been held on the memory term for 20 minutes without a break, timed from the first check that found reclaimable under
10,150 MiB, and reset by any check at or above it (`ready()`; a check the busy gate refuses reads no memory and resets nothing). Before the
first cell the 20-minute first-cell wait governs as before (exit 75, the queue retries).

**Outcomes, as registered 2026-12-12, with one added:** no valid cell again: **the window was not valid, nothing is concluded, and the
decode-after-long-prompt gap is closed as not measurable on this machine by day or night**; "Not explained" stays as written and says so.
The question, arms, blocks, metric and the stopping rule otherwise are unchanged.

## Result, 2026-12-17: the second PT7 window answered nothing (one valid pair of six)

**Not answered: one valid pair of the six registered, so nothing is concluded about A against B, and nothing about T.** The grade line
(`grade-pt7.py --window2`, `logs-pt7-2026-12-17/grade.txt`) reads `PT7 GRADE NOT ANSWERED for A against B: 1 valid pairs of the 6
registered`. The amendment of 2026-12-13 allows this window and no third, so the question closes here as not answered. The added outcome
("no valid cell again", which would close the gap as not measurable) does not apply as written: two cells were valid. One pair is not a
result, and no B / A is quoted as one. "Not explained" stays as written.

**Provenance.** Apple M1 Pro, 16 GB, AC power, no thermal warning recorded at the end. The night queue's runner started
`run-pt7-window2.sh` at 22:01:29 PST on 2026-12-17 from a clean tree at `795d46dff`; it ended at 22:27:59 PST with exit 0. The three test
binaries and `hostmem` passed the script's sha256 check, so the arms are the registered ones. The verdict selftest passed 11 of 11. At the
start, reclaimable memory read 10,256 MiB, swap used 328 MiB, and the only application open was Tailscale. All three arms' 128-token plans
passed with no capped context (arm A: `fit is tight`, 7.91 GiB needed).

**The two cells, both valid under the amended clause.** Each test process's own `compressed` and `compressed_peak` read 0 in every sample,
with no failed read, and host swap-outs did not rise.

| cell | block | arm | start (PST) | verdict | decode `fwd` ms/tok | first token s | samples / life s | page-outs | swap-ins | swap-outs | reclaimable MiB at start | load, 1 min |
|---:|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 1 | A | 22:01:48 | valid | 181.40 | 213.5 | 221 / 221.2 | +418 | +8 | +0 | 10,260 | 2.55 |
| 2 | 1 | B | 22:06:46 | valid | 179.58 | 57.2 | 65 / 65.2 | +278 | +0 | +0 | 10,203 | 3.40 |

The pair reads B − A = −1.82 ms a token (B / A 0.990). Host page-outs rose in both cells, as in all 32 cells of the two earlier runs;
under the amendment they are context. Peak footprint was 6,036 and 6,033 MiB.

**Why the window ended after two cells.** Cell 3, the T cell of block 1, never started. From 22:07:55 its start was held on every check
that reached the load and memory terms: reclaimable memory read 9,806 to 10,146 MiB at the 60 such checks, under the registered 10,150 MiB
at each (the load average was also above 4.0 at the first two, 5.68 and 4.48). At 22:27:59, 20 minutes after the first check under the
term with no check at or above it, the amendment's give-up ended the window. The five largest processes recorded at the give-up were
system ones (WindowServer 410 MB, an on-device inference service 161 MB, Spotlight 140 MB); what held the rest is not recorded.

**What is not shown.** Anything about A against B: one valid pair of six. Anything about T: no T cell ran. Any cause for the 257 ms reading
of 2026-12-04, or whether it recurs in arm B.

**Files.** `logs-pt7-2026-12-17/`: `window.log` (the script's whole output), `counters.tsv`, `grade.txt`, `verdict-selftest.txt`, each cell's
output and once-a-second process samples (`cell-<n>-<arm>.raw`, `cell-<n>-<arm>.task.tsv`) and each arm's plan output (`plan-<arm>.raw`). The
home-directory prefix is shortened to `~` in them; nothing else is changed.
