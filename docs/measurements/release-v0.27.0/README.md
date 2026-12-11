# v0.27.0: the release gate's records at the candidate `a932c0499`

The records and logs for `RELEASING.md` step 8 and the §C1 parity sweep at the release candidate `a932c0499`, the head of
`main` on 2026-12-11. The previous tag is `v0.26.0`. Every log named below is in `candidate-a932c0499/`. Nothing is tagged.

An earlier candidate, `55e0d04a6`, was not tagged: its gates found five reds, fixed before this candidate. Its records and logs
are not committed; `docs/releases/v0.27.0-checklist.md` § 5 says what they found and which pull request fixed each.

| row at `a932c0499` | machine | result | record |
|---|---|---|---|
| Metal GPU gate | Apple M1 Pro | **PASS**: 10 pass, 2 skip, 0 fail | `docs/measurements/gpu-gate/metal-20261211T174959Z-a932c049.json` |
| darwin deferred tests (`gate quick -full`) | Apple M1 Pro | **FAIL**, one red, accepted 2026-12-11: an intermittent test failure | `docs/measurements/quick-full/darwin-arm64-20261211T184109Z-a932c049.json` |
| CUDA GPU gate | the Linux CUDA box | pending | pending |
| linux deferred tests (`gate quick -full`) | the Linux CUDA box | pending | pending |
| §C1 parity sweep | the Linux CUDA box | pending | pending |

## The Mac's rows

One Apple M1 Pro with 16 GB (macOS 26.7.3), 2026-12-11 (PST). Every run used a fresh detached worktree at `a932c0499`
(`git rev-parse HEAD` is that commit and `git status --short` is empty, recorded in each provenance file) with the gitignored
fixtures placed by `scripts/worktree_fixtures.sh`, go1.27.5 (`GOTOOLCHAIN` pinned to go.mod's toolchain line) and models under
`~/models` on the internal SSD. The runs went one after another under the exclusive timing lock.

| row | at (PST) | result | record | log |
|---|---|---|---|---|
| Metal GPU gate (`go run ./cmd/gate gpu`, the heavy tier on) | 09:42:44 to 09:49:59 | **PASS**: 9 groups declared and reported; 10 pass, 2 skip, 0 fail; clean tree, heavy tier run | `docs/measurements/gpu-gate/metal-20261211T174959Z-a932c049.json` | `gate-gpu-metal.log`, `gate-gpu-metal.provenance.txt` |
| darwin deferred tests (`go run ./cmd/gate quick -full -base v0.26.0`) | 09:50:12 to 10:41:09 | **RED**: 4,647 pass, 699 skip, **1 fail**; lint 24 of 24; goldens 66 passed, 21 skipped; clean tree | `docs/measurements/quick-full/darwin-arm64-20261211T184109Z-a932c049.json` | `gate-quick-full.log`, `gate-quick-full.provenance.txt` |
| Metal device suite (evidence, not a gate row) | 10:41:18 to 11:01:40 | **GREEN**: 1,353 pass, 0 fail, 292 skip, 0 device skips | none | `metal-device-suite/verdict.log`, `metal-device-suite/provenance.txt` |
| the failing test alone, once and 50 times | 11:01:58 to 11:02:00 | 1 pass; then 6 of 50 fail | none | `rerun-moe-allformats-alone.log` |
| the failing test alone, 100 times at `55e0d04a6`, then 100 times at `a932c0499` | 11:02:09 to 11:02:12 | 10 of 100 fail; 12 of 100 fail | none | `rerun-moe-allformats-flake-control.log` |
| the failing test alone, 40 times, by hand | about 11:03 | 3 of 40 fail, with each run's subtest order | none | `rerun-moe-allformats-x40.log` |

In the deferred-tests row 163 cells were selected: 156 ran, none replayed from the test cache, and 7 are the CUDA module's,
which does not build on darwin. A skip is not a pass. `chain.sh` ran the three launchers, `run-relgate-gpu-mac.sh`, `qf-mac.sh`
and `run-device-suite-mac.sh`, one after another. The 40-run log does not record its commit or command: it ran at `a932c0499`,
in the deferred-tests row's own worktree (`git rev-parse --short=9 HEAD` printed `a932c0499` in the same command, and the only
entry `git status` listed was the row's own record file), under the exclusive timing lock, as
`go test -count=40 -timeout 10m -run '^TestMetalNativeMoEKernels_allFormats$' -v ./backend/metal/kernels/`.

### Last night's red, as it reads now

`TestPrefillDispatch_sequencesHoldTheGolden`, red at `55e0d04a6` for a stale golden, **passes**: the deferred-tests row's
`backend/metal` cell is 478 pass, 93 skip, 0 fail, and the device suite has no failure. The four other tests that were red in the
daily device suite on the morning of 2026-12-10 (`TestKVDeliveredBytes_Metal`, `TestKVPages_everyResidentFixture`,
`TestKVWindow_retentionIsBitIdentical`, `TestPrefillStepsDecline_equalsTheHandChecks`) pass in both.

### The one red: `TestMetalNativeMoEKernels_allFormats/mxfp4` (an intermittent test failure, accepted)

In the `backend/metal/kernels` cell (86 pass, 12 skip, 1 fail; `cells/test_backend_metal_kernels.log`), the `mxfp4` subtest
fails: "plain row 34: got -0.00030517578, want -9.8521996e-05 (diff 0.00020665378542616963 > tol 0.00010000985219958238)". The
other six formats pass.

- **It fails intermittently, always the same way.** Run alone it failed 6 of 50 and 12 of 100 times at `a932c0499` and 10 of 100
  times at `55e0d04a6`, and 3 of 40 times by hand, each time on row 34 with the same two values. The device suite's run of it at
  `a932c0499` passed, and so did the deferred-tests row's at `55e0d04a6`.
- **It is not new at this candidate.** The test came in with `46a687375` (2026-12-06), after `v0.26.0`. Between `55e0d04a6` and
  `a932c0499` nothing under `backend/metal` changed but the aikit pin and the prefill dispatch golden, and nothing in
  `internal/runtime/nativetab`.
- **The failure follows the subtest order.** The test ranges over a Go map (`nativetab.Kernels`, seven formats), and every
  format draws its random weight bytes from one generator seeded with 42, so the bytes `mxfp4` gets depend on which formats ran
  before it, and Go picks a map's iteration order at random. In the 40-run log every run whose order began with `iq2_xs` failed
  (3 of 3) and no other run did (37 of 37); the deferred-tests cell's failing run began with `iq2_xs` too. The other two rerun
  logs keep counts, not orders. One order in seven is about 14 percent, in line with the rates above.
- **The tolerance.** The test allows 1e-4 of the result plus 1e-4 absolute, not an error scaled to the sum of the magnitudes it
  adds up. The sum of magnitudes for row 34 in the failing order was not measured, so whether the kernel's result is within
  float32 rounding of the reference for that data is a reading, not a measurement. (The wrong value, -0.00030517578, is exactly
  5 × 2^-14, and 2^-14 is the spacing of float32 values between 512 and 1024: a float32 sum whose partial sums reach that size
  lands on such a multiple.)

**Why it is not fixed before the tag.** Any fix is under `backend/metal`, which makes both GPU-gate records and the parity sweep
stale and voids both deferred-tests records at the new commit, on both machines. It was decided on 2026-12-11 to accept the red
for this tag and fix the test after it; the entry is `docs/releases/v0.27.0-accepted.json`, under the class `test-bug`.

### The Metal GPU gate's two skips, and what it does not run

- The two skips are the gate's own: the clean-GPU check (no `nvidia-smi` on this host) and 33 CI hygiene steps that run only on
  Linux. A skip is not a pass; the Linux box's run covers the second.
- Its "full metal suite" cell builds `./backend/metal/` without `goinfer_testhooks`, and its resident-parity cell runs only the
  tests its `-run` pattern (`metalParityRun` in `cmd/gate/parity.go`) names. The five tests above build only under that tag and
  match no part of that pattern, so the gate's PASS says nothing about them. Every Metal cell of the gate tests the package
  `./backend/metal/` alone (`metalCellGroups` in `cmd/gate/grade_gpu_metal.go`), so the failing kernel test, in
  `./backend/metal/kernels`, is not in it either. The deferred-tests row and the device suite are what ran them.

### The two all-skipped cells in the deferred-tests row

The gate prints both as UNVERIFIED: every test in them skipped, as at `55e0d04a6`.

- `constrain [checkpoint]`: `TestConfidenceCost_C1` and `TestMaskCost_P20` need `GOINFER_HEAVY_TESTS=1` for a real tokenizer.
- `backend/metal/internal/towers [checkpoint]`: `TestG4AMetal_realParity` and `TestG4VMetal_realParity` need
  `GOINFER_EG2_REAL=1`. **The Metal real-checkpoint tower parity therefore ran in no gate.** The `v0.26.0` row had no such cell.

Both cells' logs are in `cells/`, with the `backend/metal` cell's (`cells/test_backend_metal.log.gz`).

### Fixtures, and what skips for the lack of one

The fixture script placed 21 copied and 3 cloned entries (5,036 MB of clones) plus one symlink, as at `55e0d04a6`; the `v0.26.0`
runs on this machine placed 23 and 5 plus one. Each run kept the list of what it placed (`fixtures-gate-gpu.list`,
`fixtures-quick-full.list`, `fixtures-device-suite.list`: the same 25 entries). The deferred-tests row's skips are 76
`missing-fixture`, 3 `no-gpu-device`, 347 `heavy-model`, 198 `integration-env` and 75 other.
`TestQwen35ResidentParityMetal/lfm2-tiny` still skips on every machine: it looks for its fixture under `decoder/testdata/`, and
the committed `lfm2-tiny` fixture is at `testdata/lfm2-tiny` (`backend/metal/qwen35_resident_parity_test.go`).

### Paths in the logs

The logs, launchers and provenance files carry the home-directory paths of the machine they ran on (worktree, run directory,
module cache), as the `v0.26.0` logs do. They are kept as written.

## The Linux CUDA box's rows

*Pending: the CUDA GPU gate, the linux deferred tests, the §C1 parity sweep and the CPU suites under Intel SDE (Pre-flight
step 10) are running at `a932c0499`. This section is written when their records arrive.*

| row | at (PST) | result | record | log |
|---|---|---|---|---|
| CUDA GPU gate (`go run ./cmd/gate gpu`, the heavy tier on) | pending | pending | pending | pending |
| linux deferred tests (`go run ./cmd/gate quick -full -base v0.26.0`) | pending | pending | pending | pending |
| §C1 parity sweep (`go run ./cmd/gate parity`) | pending | pending | pending | pending |
| Pre-flight step 10, the CPU suites under Intel SDE | pending | pending | none (`gate release` has no SDE row) | pending |
