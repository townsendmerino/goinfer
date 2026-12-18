# PT19: one real disk thrash against the serving pressure guard on the Mac

Registered 2026-12-17, before any run (approved as drafted by the coordinator, 07:30 PST). Answers `docs/code-notes/guards.md`
§ "What has not been shown", first bullet. Tier 1 (one small real model), not a timed number: rigor is the light kind,
but the bands are fixed here first because the result settles whether the macOS guard is believed.

## Registration

**Question.** Under real disk swap on this Mac (M1 Pro, 16 GB), does the serving guard of 2026-12-15 trip, with the
`vm.compressor.swapper.swap{in,out}s_pressure` counters moving past its thresholds, and clear on its own once the
pressure is gone? And with the same server and no hog, does it stay untripped?

**Load.** `serve-metal` built at `main` (the queue tree's HEAD, sha256 recorded), Phi-3 mini q4k, `-backend metal -ctx 4096`
(2 slots x 4,096: 2.62 GiB weights + 3.02 GiB KV), served from `~/models`. A client sends one 3,900-token prompt and
decodes 256 tokens in a loop, so the server's pages stay hot. The memory hog: a small script (committed beside the
record) that allocates `H` GiB as anonymous memory, touches every 16 KiB page, then rewrites a random 1 GiB slice every
second for the rest of the step, so its pages keep coming back from the compressor and from disk. `H` is chosen
against the reading at the start: `H = reclaimable_at_start - 1 GiB`, then +2 GiB a step.

**Steps** (each a fixed 4 minutes, then 2 minutes with the hog killed):
0. Control: server and client, no hog. 6 minutes.
1. H0 = reclaimable - 1 GiB. 2. H0 + 2 GiB. 3. H0 + 4 GiB. Stop at the first step that trips and then recovers.

**Read once a second, to a TSV:** `kern.memorystatus_vm_pressure_level`, both `_pressure` counters, `vm_stat` swapins and
swapouts, `vm.swapusage`, the hog's and the server's footprint (`hostmem -pid`), and the server's `/health` (`halted`,
`halt_reason`, `swap_guard_tripped`). Also the server log's guard lines and every client request's status (200 or 503).

**What must happen (pass).**
- Control: no trip, no 503, for the full 6 minutes.
- In a hog step: the server trips. `/health` shows `halted` with one of the guard's own reasons. Within 10 s of the trip,
  the `_pressure` counters show more than 32 MiB of swap-ins or 128 MiB of swap-outs (more than 64 MiB combined under
  WARN). After the hog is killed, the trip clears within 30 s of calm plus one poll, and the next request is served
  (200).

**Outcomes.**
- Pass on every point: the guards.md bullet is closed for macOS, and the record is cited from it.
- The `_pressure` counters pass a threshold and no trip follows within 10 s: **red**. It is a guard defect, and it gets
  a row in `TestServingGuardIncidents` before any fix.
- A trip on `critical` alone, with the counters under the thresholds: partial. The level trip is shown and the I/O-rate
  trip is not. Record it; the next step runs.
- A trip that does not clear within 2 minutes after the hog is killed: **red** (rule 2, "must be able to clear").
- A trip in the control step: **red** (a false trip).
- No step produces disk swap I/O over the thresholds: not reproducible at these sizes. Record it, and go no larger.

**Void (re-run, listed, never pooled).** On battery. The timing lock not held exclusively for the whole run. The
`_pressure` sysctls unreadable at the start. Another goinfer server or timed job running. A desktop app other than the
terminal open (its memory makes `H` unknown). Free disk under 30 GB at the start, since the swap files grow on the same
SSD.

**Safety and stopping.** A watchdog kills the hog when system swap used reaches 8 GiB or free disk falls under 20 GB,
and at the end of every step. The whole run is at most 30 minutes. Before it starts, the `~/models` checkpoint is
fit-checked by the server's own plan. It runs with nobody using the Mac (by day with the apps closed at the maintainer's
word, or at night; the coordinator chooses). No guard threshold, default or bypass flag changes, and
`GOINFER_SWAP_GUARD` is unset.

**Cost.** About 25 minutes of wall time with three steps. Writing the hog, client and sampler scripts and running a smoke
by day without the hog: about an hour.

## How the scripts read the registration

Written with the scripts, before any hog step has run. Where the registration left a detail open, this is the reading:

- **Files.** `run-pt19.sh` (the job), `hog.py`, `client.py`, `sampler.py` (one row a second), `watchdog.py`, `grade.py` (the
  outcomes above, applied to the run's TSVs) and `grade_selftest.py` (synthetic runs, one for each outcome; seconds). Logs
  go to `~/goinfer-logs/pt19-mac-thrash/<stamp>/`; the results are copied here when the run is graded.
- **When it runs.** Night, the queue's third job, after PT7 and PT17. The coordinator chose this on 2026-12-17. The
  night runner holds the exclusive timing lock and the job inherits it. Run by hand, the script takes the lock itself
  and exits 75 when the lock is held.
- **Start checks** (a refusal exits 75, so the queue retries until 04:00): the exclusive lock; no other goinfer server,
  Ollama, llama.cpp, mlx-lm server or Go test binary running; no app from `/Applications` open other than Tailscale (the
  network agent) and a terminal; AC power; both `_pressure` sysctls readable; at least 30 GB of free disk. The server's
  own plan is the fit check: if it does not come up, the job refuses with the server's lines quoted.
- **H0.** "Reclaimable at the start" is read at the start of hog step 1. The server is loaded by then and the client is
  running, so H0 is sized against what is actually left.
- **The client** sends a prompt of about 3,800 tokens with 256 tokens decoded, greedy. Each prompt starts with its
  request number, so every request prefills again.
- **Trip** is a sample where `/health` reads `halted` or `swap_guard_tripped` true. The "counters within 10 s" check looks
  for a 10 s delta of the `_pressure` counters over the guard's thresholds (pages of 16 KiB) within 10 s either side of
  the trip.
- **Clearing.** "Calm" starts at the first sample after the kill where those deltas are under the thresholds and the
  level is not critical. The clear passes when it comes within 33 s of that (30 s calm, plus a 2 s guard poll, plus a
  1 s sample) and a request after it returns 200. A clear that comes later but before the step ends grades
  `pass-trip-slow-clear`, which counts as partial. Still halted at the step's end, 2 minutes after the kill, is red.
- **Ladder.** It stops after the first step that trips, or when the next step would end past 30 minutes.
- **The smoke** (`PT19_SMOKE=1`): the control step alone, for 2 minutes, with no hog. It passes when every sampler field
  was read in every sample, at least one request returned 200, and nothing tripped. It does not enforce the AC and apps
  checks; it records them.

## Smoke, 2026-12-17 07:28–07:30 PST (no hog; by day; not part of any result)

The smoke ran at `673831339` with the server built there. Conditions: on battery, the Claude app and Xcode open, 9,411
MiB reclaimable before the load, swap 1,785 MiB used. Logs: `~/goinfer-logs/pt19-mac-thrash/20261217-072829-smoke/`.

- **The sampler read every field in all 121 samples**: the level, both `_pressure` counters, `vm_stat`, swap, disk,
  reclaimable, the server's footprint and `/health`. The client's prompt was 3,696 tokens, and a request took about 31 s.
- **The guard tripped in the no-hog control** at 07:29:10, with the log line "swap guard: TRIPPED — active disk swap-in
  thrashing (+64.6 MiB in 10s)". The `_pressure` swap-in counter jumped 3,272 pages (51 MiB) between two samples at
  07:29:09, and its largest 10 s delta in the step was 68.9 MiB. The level was normal at the trip.
- **It had not cleared at the step's end**, 85 s later, and every request after the trip got a 503. The guard never saw
  30 s of calm: the 10 s swap-in delta went past 32 MiB again at 07:29:53 (33.8) and 07:30:23 (38.0), and WARN with
  more than 64 MiB of combined I/O read at 07:29:33. That is the guard's rule working, not a failure to clear.
- **Smoke grade: FAIL on "nothing tripped"; the fields check passed.** The first grader read only `halted`, which
  `/health` leaves false on a swap-guard trip (`status` reads "halted" and `swap_guard_tripped` reads true), so it
  printed PASS. The smoke check now reads both fields. The run's grade already did.
- **What this says.** On this Mac by day, with apps open and the machine on battery, other processes' swap-in is enough
  to trip the serving guard while Phi-3 serves. The night run's start checks refuse open apps, and its control step will
  show whether the trip happens with them closed. A trip there grades red-false-trip.
- **Also seen:** a 503's reason says "swap guard tripped: swap grew past the guard threshold", which is older wording
  than the server log's "active disk swap-in thrashing".

## Amendment, 2026-12-18: the re-run, before it runs

The result below was graded by a defective search and stopped on a trip the hog did not cause. The serving rule it ran under has
changed since (#1884, #1888). These are the changes for the re-run. The ladder (H0, +2, +4 GiB), the 30-minute cap, the watchdog
(8 GiB swap used, 20 GB free disk), the void rules and the pass conditions are unchanged.

1. **Grader.** The clear, the calm before it and the 200 after it are looked for from the trip, or from the hog's kill when that is
   later, for every trip in the step; the worst one sets the grade. A `/health` sample that could not be read keeps the state before
   it, so a missed reading is not a clear. `grade_selftest.py` has the cases, and they were red on the old grader first. The run
   below still grades RED `red-no-clear` ("22 s observed after it and the kill").
2. **Step length.** When the guard has tripped, the step goes on past its 2 minutes until the guard has cleared and a request sent
   after the clear was answered 200, or until the trip has stood 120 s counted from the trip or the kill, whichever is later
   (`step_wait.py`). At most 3 minutes more, inside the 30-minute cap. The red bar is the registered 2 minutes, counted the same way.
3. **H0** stays the reading taken at the start of hog step 1, with the server loaded and the client running: reclaimable memory less
   1 GiB, rounded down, at least 1 GiB. That is the memory that is left, so step 1 is meant to fit and steps 2 and 3 to overcommit by
   about 1 and 3 GiB. Last night's 1 GiB was that rule working (2,169 MiB left). A reading from before the load (13,234 MiB) would
   start the ladder at 11 GiB on a machine whose server takes about 9, which goes straight to the watchdog's limit.
4. **The hog's pages are random bytes.** The old hog wrote one byte into each zeroed 16 KiB page. Such a page compresses to 0.2% (zlib), so
   macOS could have held the whole ladder in its compressor with no disk swap. The new hog's pages do not compress (100%), and its log
   line says so. It still writes to every page of a random 1 GiB slice once a second. Expect heavy SSD writes in steps 2 and 3.
5. **What must trip now** (`docs/code-notes/guards.md`, "What trips"). Over 10 s of the `_pressure` counters: swap-out over 128 MiB; swap-in
   over 32 MiB with any swap-out in the same 10 s, or with the kernel at WARN or above; more than 64 MiB of both together under WARN
   (two guard polls; the grader asks for WARN in 3 s of samples). Critical pressure trips by itself, and so does system swap 4,096 MiB
   over its baseline, which the grader does not check. **Swap-in alone at normal pressure need not trip**, so it is no longer a red
   when it does not, and a trip on it alone is not a pass.
6. **Calm now** means: not critical, no swap-out at all in the last 10 s, swap used up by no more than 64 MiB in the last 10 s, and no
   swap-in over 32 MiB at WARN or above. The clear is due within 30 s of that plus a 2 s poll and a 1 s sample, as before.
7. **Does the guard clear by itself?** Nothing in the job restarts the server, reloads the model or touches the guard, so any clear
   is the guard's own. The grade prints each trip with its clear, how long after the trip and the kill it came and how much calm came
   before it, and the run log keeps the server's `TRIPPED` and `recovered` lines. The record states the answer.
8. **Build.** `serve-metal` from the queued tree's HEAD, on a `main` that contains both #1884 and #1888. A server that exits during a hog
   step voids the run (a `VOID` line in the log).

## Result, 2026-12-17 22:43–22:55 PST: graded RED (`red-no-clear`); real disk thrash was not reproduced

**The script's grade, as printed: `PT19 GRADE: RED red-no-clear`** (`results-2026-12-17/grade.txt`). It stands as the grade. Read
against the samples, the run shows less than the label says: the control passed, the 1 GiB hog produced no disk swap I/O near the
guard's thresholds and no trip, and the one trip came after the hog was gone, on pages read back from swap, too close to the step's end
for a clear to be observable. Real disk thrash was not reproduced, so `docs/code-notes/guards.md` § "What has not been shown" keeps its
first bullet open.

**Provenance.** Apple M1 Pro, 16 GB, the night queue's third job under its exclusive timing lock, started 22:43:33 PST on 2026-12-17.
`serve-metal` built at `4b1313e47` (sha256 `f9f84890…`), Phi-3 mini q4k from `~/models`, `-backend metal -ctx 4096`, `GOINFER_SWAP_GUARD`
unset. Start checks: AC power; no application open besides Tailscale and a terminal; both `_pressure` sysctls read; 50 GB free disk;
swap used 1,226 MiB; 13,234 MiB reclaimable. The server's plan: `metal-resident (q4k)`, 2 KV slots x 4,096 (3.02 GiB KV, weights
2.62 GiB, budget 8.61 GiB). The sampler read every field in every sample (723, no failed read). The pressure level read 1 (normal) in
every sample of the run, and the `_pressure` swap-out counter (and `vm_stat`'s Swapouts) did not move from the first sample to the last.

**Control, 22:43:38–22:49:39: ok.** 361 samples, 11 requests, all 200, no 503 and no trip. The largest 10 s swap-in delta was
20.1 MiB, under the guard's 32 MiB.

**Hog step 1.** Reclaimable memory read 2,169 MiB at its start (the loaded server's footprint was 6,172 MiB), so H0 = 1 GiB.
- **While the hog ran (22:49:39–22:53:40): no trip.** The hog filled 1 GiB in 0.1 s and held a 1,030 MiB footprint. The largest 10 s
  swap-in delta was 29.7 MiB and swap-outs did not move, so the guard's I/O thresholds were never reached; swap used fell from 1,154 to
  1,066 MiB. Requests 12 to 23 returned 200. The hog stopped on its own 240 s limit (`HOG exit after 241s`) as the script's kill came at
  22:53:40.
- **After the hog was gone: a trip at 22:55:18, 98 s after the kill.** The `_pressure` swap-in counter jumped from 22:55:16, its 10 s
  delta reading 34.6, 43.2 and 48.3 MiB at 22:55:16 to 22:55:18 (the server logged `TRIPPED — active disk swap-in thrashing (+48.1 MiB
  in 10s)`) and peaking at 67.1 MiB at 22:55:25. Swap-outs stayed flat, the level stayed normal and swap used fell (1,066 to 978 MiB):
  pages already on disk were being read back, not memory being pushed out. Within 10 s of the trip the counters were past the
  threshold, so the trip matched the guard's swap-in rule. Requests 24 to 35 got 503 with `swap guard tripped`; request 23, under way
  at the trip, returned 200.
- **The step ended at 22:55:40, 22 s after the trip,** still tripped. The 10 s swap-in delta fell under 32 MiB from 22:55:28, so at the
  end there had been about 12 s of calm against the 30 s the guard waits for. A clear could not have been observed: "no clear" was
  not tested, and the `red-no-clear` label comes from the grader's rule (still tripped at the step's end), not from a guard that failed
  to recover.
- The ladder stops after the first step that trips, so the 3 and 5 GiB steps did not run.

**A grader defect, reported and not fixed here.** `grade.py` looks for the clear and for calm from the kill onward, not from the trip. In
this run the trip came after the kill, so it printed `cleared 22:53:41 (calm from 22:53:41)`, a clear earlier than the trip at 22:55:18,
and `200 after clear: True` from requests that ran before the trip. The grade was set by the step-end check, which read correctly; with a
trip after the kill that did clear before the step's end, the same search could have graded a pass without seeing the clear. The
`(None)` after the trip time is `/health`'s `halt_reason`, which a swap-guard trip leaves empty, as the smoke found.

**What the data shows, beside the grade.** The serving guard tripped once, on its swap-in rate rule, from swap read back with the
pressure level normal. That is the same shape as the day smoke's trip without a hog. Whether a read-back burst should trip the guard is
a question for the guard, not for this record. Disk swap-outs under a hog, the thrash this run was registered to produce, did not happen
at 1 GiB, and nothing larger ran.

**Files.** `results-2026-12-17/`: `samples.tsv` (one row a second), `requests.tsv`, `steps.tsv`, `run.log`, `serve.log`, `hog.log`,
`watchdog.log` and `grade.txt`, copied from the run's log folder. The home-directory prefix is shortened to `~` in them; nothing else is
changed.

## Result, 2026-12-18 07:55–08:13 PST: PASS

**The script's grade, as printed: `PT19 GRADE: PASS (trip, _pressure counters past the threshold, recovery, and a clean control)`**
(`results-2026-12-18/grade.txt`). Checked against `samples.tsv` and `requests.tsv`: the control and the 1 GiB step were clean, and at
3 GiB the guard tripped on real disk swap-out 2.9 s into the step, cleared by itself and served again. It did that three times with the
hog still running, and did not trip after the hog was killed.

**Provenance.** Apple M1 Pro, 16 GB, by day at the maintainer's word, through the night queue's runner under its exclusive timing lock,
under the amendment above. `serve-metal` built at `eea78d101` (sha256 `9fe9bc38…`), which has #1884 and #1888; Phi-3 mini q4k from
`~/models`, `-backend metal -ctx 4096`, `GOINFER_SWAP_GUARD` unset. Start checks: AC power; no application open besides Tailscale and a
terminal; both `_pressure` sysctls read; 40 GB free disk; swap used 955 MiB; 12,992 MiB reclaimable. The server's plan:
`metal-resident (q4k)`, 2 KV slots x 4,096. 1,081 samples, none with a failed read. The watchdog did not fire.

| step | pressure level | largest 10 s swap-in / swap-out, MiB | swap used, MiB | trips | requests |
|---|---|---|---|---:|---|
| control, no hog | 1 (normal) in all 360 samples | 14.3 / 0 | 939 to 955 | 0 | 11, all 200 |
| 1 GiB | 1 in all 361 | 13.7 / 0 | 907 to 939 | 0 | 12, all 200 |
| 3 GiB | 1 in 311, 2 (warn) in 49, never 4 | 1,072.3 / 1,390.0 | 907 to 2,449 | 3 | 8 of 200, 79 of 503 |

**The three trips, all in the 3 GiB step** (hog started 08:07:06, killed 08:11:06; its pages do not compress):

| trip | the server's reason | cleared | calm before the clear | hog |
|---|---|---|---|---|
| 08:07:09 | swap-out burst, +200.9 MiB in 10 s | 08:08:09 | 32 s | running |
| 08:08:33 | swap-in thrashing, +239.7 MiB in 10 s | 08:09:19 | 31 s | running |
| 08:09:53 | swap-in thrashing, +83.6 MiB in 10 s | 08:10:41 | 31 s | running, killed 25 s later |

- **Every clear was the guard's own:** nothing restarted the server or touched the guard. The client's next request after each clear was
  answered 200 (requests 60, 94 and 107). Each started a fraction of a second before the once-a-second sampler read the clear, so
  `grade.py` credits the request after it instead; both are 200 each time.
- **After the kill: no trip.** From 10 s after it to the end, the largest 10 s swap-in was 7.5 MiB and swap-out was 0.
- **A detail the samples do not explain.** Swap-in trips serving only beside swap-out or at WARN. At the second trip the samples show
  no swap-out for 65 s before it and the level at 1, reading 2 only from 5 s after. The guard polls at other moments than the
  sampler, so a short WARN between samples would account for it; the records do not show one.

**What this pass does not show.**
- It is one model on one machine in one run.
- The pressure level reached WARN, never critical, so the trip on critical pressure was not exercised. Neither was the trip on system
  swap 4,096 MiB over its baseline: swap used rose by about 1,500 MiB.
- The 5 GiB step did not run, because the ladder stops at the first step that trips and recovers.
- **The guard did not keep the server shut while the cause was still there.** It admitted work with the hog running and tripped again,
  twice. That is the accepted trade of the recovery rule (`docs/code-notes/guards.md`, "What trips": "serving can resume while memory is
  still tight, and then trip again").

This is the registration's "pass on every point", so the macOS bullet of `docs/code-notes/guards.md` § "What has not been shown" is closed.

**Files.** `results-2026-12-18/`: the same files as `results-2026-12-17/`, with the home-directory prefix shortened to `~` and the runner's
own lines not included in `run.log`.
