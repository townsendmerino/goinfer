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
