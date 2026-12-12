# v0.27.0: the release gate's records at the candidate `a932c0499`

The records and logs for `RELEASING.md` step 8 and the §C1 parity sweep at the release candidate `a932c0499`, the head of
`main` on 2026-12-11. The previous tag is `v0.26.0`. Every log named below is in `candidate-a932c0499/`. Nothing is tagged.

An earlier candidate, `55e0d04a6`, was not tagged: its gates found five reds, fixed before this candidate. Its records and logs
are not committed; `docs/releases/v0.27.0-checklist.md` § 5 says what they found and which pull request fixed each.

| row at `a932c0499` | machine | result | record |
|---|---|---|---|
| Metal GPU gate | Apple M1 Pro | **PASS**: 10 pass, 2 skip, 0 fail | `docs/measurements/gpu-gate/metal-20261211T174959Z-a932c049.json` |
| darwin deferred tests (`gate quick -full`) | Apple M1 Pro | **FAIL**, one red, accepted 2026-12-11: an intermittent test failure | `docs/measurements/quick-full/darwin-arm64-20261211T184109Z-a932c049.json` |
| CUDA GPU gate | amd64 Linux, RTX 2070 SUPER | **PASS**: 14 pass, 1 skip, 0 fail | `docs/measurements/gpu-gate/cuda-20261211T232932Z-a932c049.json` |
| linux deferred tests (`gate quick -full`) | amd64 Linux, RTX 2070 SUPER | **PASS**: 4,748 pass, 658 skip, 0 fail | `docs/measurements/quick-full/linux-amd64-20261211T183911Z-a932c049.json` |
| §C1 parity sweep | amd64 Linux, RTX 2070 SUPER | **PASS**: 96 required gates green, 0 blockers, 2 coverage gaps | `docs/measurements/parity-sweep/parity-20261211T210635Z-a932c049.json` |
| the CPU suites under Intel SDE (Pre-flight step 10; not a gate row) | amd64 Linux | no unexpected failure | none |
| GPU output against the CPU's on tiny checkpoints, where the gates skipped it (by hand; not a gate row) | RTX 2070 SUPER; Apple M1 Pro | every run passes | none; `resident-parity-by-hand/` (below) |
| x86 CPU against llama.cpp (evidence for the release notes; not a gate row) | AMD Ryzen 9 5900XT, boost off | 20 rows behind, 1 ahead, 2 ambiguous of 23; 20 of 20 cells valid | none; `docs/measurements/x86-llamacpp-v0.27.0-2026-12-11/README.md` |
| Q4_K verify-shape timing (evidence for one sentence of the release notes; not a gate row, not a benchmark row) | RTX 2070 SUPER | one run, 2026-12-10, at `273a79f0b` | none; the log is `q4k-shapes-2070s-run1.log` (below) |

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
| after the gate: a scratch test, not in the candidate tree, replaying `mxfp4`'s data for each of the 64 sets of formats that can run before it | 11:08 | 1 set of 64 fails, the gate's failure bit for bit; the kernel's error is at float32 rounding | none | `native-moe-subsets.log` |
| after the gate: the same scratch test, every format over 200 seeds | 11:08 | every format within about 2 float32 roundoffs of its sum of magnitudes | none | `native-moe-seeds.log` |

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
  logs keep counts, not orders. The formats other than `mxfp4` each draw a fixed number of bytes, so `mxfp4`'s data depends
  only on which set of formats ran before it.
- **The kernel is correct to float32 accumulation; the tolerance asked for more.** Measured after the gate run, on this Mac's
  GPU, with a scratch test that is not in the candidate tree. Replaying all 64 sets of formats that can run before `mxfp4`,
  exactly one fails, `iq1_s`, `iq2_xs` and `nvfp4` before it, and it reproduces the gate's failure bit for bit
  (`native-moe-subsets.log`). For row 34 the sum of magnitudes Σ|w·a| is 10,850.4, and the kernel's difference from the CPU
  reference is 1.9e-8 of it, below one float32 unit roundoff (2^-24, about 6e-8). The worst row of that set's output is 5.14e-8
  of its sum, and the worst over all 64 sets 8.4e-8. The test allows 1e-4 of the result plus 1e-4 absolute, and the result here
  is a residue of about 1e-4 left by terms in the thousands, so the bar asked for more than float32 can give. Over 200 seeds,
  every format is within about 2 roundoffs of its sum of magnitudes, and every format but `nvfp4` exceeds the old bar on some
  draw (`native-moe-seeds.log`).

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

## The Q4_K verify-shape timing on an RTX 2070 SUPER (evidence for the release notes)

`q4k-shapes-2070s-run1.log` is one run of `TestPrefillG32_q4kShapesSpeed` (`backend/cuda/actgroup_phi3_resident_test.go`), the
evidence for the release notes' "Known gaps" sentence on the Q4_K verify shape. It is not a gate row and not a row of
`docs/benchmarks.md`.

- **From the log itself.** It started on 2026-12-10 at 14:46:08 PST and ended at 14:49:22. The card is an NVIDIA GeForce RTX
  2070 SUPER on driver 620.70.06, at 50 °C, with 402 MiB of it in use before the test. At the start the 1-minute load average
  was 2.32 (5-minute 0.57) and 5 users were logged in. The test prints "µs a pass, best of five interleaved rounds" with the
  columns decode×M, base, r4m16, pf_r2m4, pf_r2m8, pp_r2m4@80, pp_r2m4@3 and the shape `q4kRowsShape` picks, for five weight
  shapes (N × K from 17408 × 5120 down to 1024 × 5120) at 1 to 16 rows.
- **From issue #1579.** The maintainer's comment of 2026-12-10 22:52 UTC (14:52 PST, three minutes after the log ends) names the
  test and says it ran unchanged at `273a79f0b`. The log itself names no commit.
- **From the tree.** `git diff --stat 273a79f0b a932c0499 -- backend/cuda/actgroup_phi3_resident_test.go
  backend/cuda/prefill_g32.cu backend/cuda/testdata/prefill_g32.ptx backend/cuda/prefill_kernels.go
  backend/cuda/prefill_scratch.go backend/cuda/internal/launchgeom/launchgeom.go backend/cuda/actgroup.cu` prints nothing: the
  test, the kernels' source, the PTX the module embeds (`testdata/prefill_g32.ptx`), `q4kRowsShape` and its floor
  (`ppMinWeights`), the binding and the launch geometry are byte-identical at the candidate. The `base` column is the kernel
  `v0.26.0` ran for a Q4_K rows pass: there `bGemvRowsG32` launched `bQ4KRows`, bound to the entry `gemv_q4k_g32_rows`, which
  `prefill_g32.cu` builds at 2 output rows a warp (`RN`) and 8 activation rows a tile (`MT`); that entry's PTX is the same at
  `v0.26.0` and at the candidate.
- **Not established.** The exact command line; whether the timing lock was held; whether a desktop session was logged in (402
  MiB in use and 5 users fit one: `v0.26.0`'s CUDA GPU-gate provenance shows 392 MiB in use, on a run its README says had a
  desktop session logged in throughout). It is one run. The test
  times each kernel alone, 100 launches back to back on one random weight, not inside a model's speculative verify.

## The Linux rows

One amd64 Linux machine with an NVIDIA GeForce RTX 2070 SUPER (8 GB) on driver 620.70.06, 2026-12-11 (PST). Every run used one
worktree at `a932c0499` (`git rev-parse HEAD` is that commit and `git status --short` is empty at each run's start and end,
recorded in each provenance file), go1.27.5 (`GOTOOLCHAIN` pinned in `cuda-launchers/env.sh`) and models under `~/models`. The
worktree's `go.work` has no `use` line for aikit and `go.mod` no `replace`, so every run resolved aikit `v2.2.1` from the module
cache (`go list -m`, read on the machine on 2026-12-11). The runs went one after another; their launchers are in
`cuda-launchers/`.

| row | at (PST) | result | record | log |
|---|---|---|---|---|
| linux deferred tests (`go run ./cmd/gate quick -full -base v0.26.0 -timeout 120m`) | 09:45:33 to 10:39:11 | **GREEN**: 4,748 pass, 658 skip, 0 fail; 171 cells, 167 ran, none replayed from the test cache, 4 not runnable here (the Metal module); lint 24 of 24; goldens 84 passed, 3 skipped; clean tree | `docs/measurements/quick-full/linux-amd64-20261211T183911Z-a932c049.json` | `gate-quick-full-linux.log`, `gate-quick-full-linux.provenance.txt` |
| §C1 parity sweep (`go run ./cmd/gate parity`, `REALCKPT=1`) | 10:40:12 to 13:06:36 | **PASS**: all 96 required gates green, 0 blockers, 2 coverage gaps. `./decoder/ ./tokenizer/` 1,348 pass, 73 skip, 0 fail in 48 min; the real-checkpoint cell 49 pass, 10 skip, 0 fail in 1 h 38 min; clean tree | `docs/measurements/parity-sweep/parity-20261211T210635Z-a932c049.json` | `parity-sweep.log`, `parity-sweep.provenance.txt` |
| CUDA GPU gate (`go run ./cmd/gate gpu`, the heavy tier on, through `docs/measurements/gate-gpu-night-2026-10-06/run-gate-gpu.sh`) | 13:07:37 to 15:29:37 | **PASS**: 10 groups declared and reported; 14 pass, 1 skip, 0 fail; the heavy tier ran 718 tests and skipped 72; clean tree | `docs/measurements/gpu-gate/cuda-20261211T232932Z-a932c049.json` | `gate-gpu-cuda.log`, `gate-gpu-cuda.provenance.txt` |
| the CUDA towers with the heavy tests on (evidence, not a gate row): `GOINFER_HEAVY_TESTS=1 go test -count=1 -tags 'cuda goinfer_testhooks' -v ./backend/cuda/internal/towers/` | 15:30:38 to 15:38:51 | `ok`: 65 pass, 2 skip, 0 fail, counting subtests | none | `towers-heavy/towers-heavy.log`, `towers-heavy/provenance.txt` |
| Pre-flight step 10, the CPU suites under Intel SDE 10.13.1 (evidence, not a gate row) | 15:39:52 to 16:08:58 | **no unexpected failure** on the three emulated CPUs (hsw, icx, spr). Registered recipe: `linalg` 201 / 190 / 190 pass, decoder 160 / 159 / 159 pass; the GGUF K-quant leg (`-run ^TestGGUF_`): decoder 17 pass on each; 0 fail and 0 timeouts in every leg | none (`gate release` has no SDE row) | `sde/` (`summary.txt`, `summary-kquant.txt`, the per-CPU logs, `provenance.txt`) |

The deferred-tests run held the timing lock shared, as its log says. At the GPU gate's start the 1-minute load average was 5.65,
just after the parity sweep, and `loginctl` listed 6 sessions. `kwin_wayland` held a 22 MiB CUDA context at the start and end
of every run (466 MiB of the card in use by others at the gate's start). The SDE run built the decoder test binary at the candidate and
`linalg` from an aikit worktree at `v2.2.1` (`provenance.txt` names its commit). The per-test JSON logs each run wrote stay on
the machine; the summary logs here are what the gates printed.

### Last night's reds, as they read now

All four Linux reds at `55e0d04a6` pass at `a932c0499`. Each result was read from the per-test JSON logs of these runs:

- `TestPrefillChunked_bitIdenticalReal0p5B` (the CPU engine's panic) passes in the deferred-tests row, in its own cell (16 min
  44 s), and in the parity sweep's `./decoder/ ./tokenizer/` cell, which this time ran to its end: the gates the panic stopped
  there at `55e0d04a6` ran, and every required gate is green.
- `TestGraniteDenseReal_gate` (the load refusal) passes in the parity sweep. The machine's Granite 4.2 3B checkpoint keeps the
  index as first published (sha256 `281a9fd788ed108b66ec5fc6e4147c882a9a3c2e8571930029ad19103b23eca8`): reading its two shards'
  headers, 101 of its 363 entries name a shard that does not hold the tensor, so the pass is aikit `v2.2.1`'s fallback at work.
- `TestKSO1C_laneBytes` passes in the GPU gate's heavy tier (`cuda-heavy-small`); it skips in the deferred tests' `backend/cuda
  [checkpoint]` cell and in the GPU gate's parity cell.
- `TestTowerGolden_webgpu` (the driver anchor) passes in the deferred tests' `backend/webgpu [checkpoint]` cell and in the GPU
  gate's WebGPU suite (Vulkan).

### Skips, compared with `v0.26.0`

- **CUDA GPU gate.** The one skip is the gate's own: 28 CI hygiene steps that run only on darwin (`v0.26.0`: 26); the Mac's
  run covers them. The heavy tier ran 718 tests and skipped 72 (`v0.26.0`: 692 and 64). Four heavy groups skipped whole because
  their checkpoints are not on the machine, the same four as `v0.26.0`: `qwen1.5-moe` (1 test), `deepseek-v2-lite` (1),
  `qwen3.5-9b` (4) and `flint` (1). In the drain group, `TestAllocFloor` and `TestMoERouteDemandThreshold` skipped themselves on
  the desktop's CUDA context, as at `v0.26.0`; the gate prints the group as PASS.
- **KV10.** `TestKV10_longContextFidelity` passes and prints "DEGRADES" at depth 3,900 and "FAILS" at depth 65,536. Those are the
  registered bands labelling a logged reading (`kv10Judge` in `backend/cuda/kv3_longprefill_test.go`); only a NaN or Inf fails
  the test. The readings (minimum cosine 0.993464 and 0.985323, mean KL 1.491e-02 and 1.241e-02 nats) are the same as in
  `v0.26.0`'s log and as the test's recorded values.
- **Swap.** The heavy groups' peak process swap was 353 MB (`gemma3-4b`), 210 MB (`7b-8b`), 84 MB (`gemma4-26b`) and 66 MB
  (`small`); every other group that ran read 0 MB, and the four skipped groups have no reading.
- **Deferred tests.** 658 skips: `missing-fixture` 9, `no-gpu-device` 14, `heavy-model` 417, `integration-env` 133, other 85
  (`v0.26.0`: 631 skips; 8, 12, 405, 127, 79). One cell is printed UNVERIFIED because every test in it skipped,
  `constrain [checkpoint]`, as at `v0.26.0`. Lint is 24 steps (`v0.26.0`: 25), goldens 84 passed and 3 skipped (`v0.26.0`: 61
  and 3).
- **Towers by hand.** The two skips are `TestS17LeverA_wholeTower` and `TestSiglipCUDA_speed`, measurements that run only with
  `GOINFER_MEASURE_TESTS=1`.

### The two coverage gaps

Both are required gates whose asset has never been built, reported and not counted as blockers, and they are the same two as
`v0.26.0`'s sweep: `TestQwen3NextReal_oracle` (the gate's note, of 2026-09-18, prices it at about 59.3 GB against a fit ceiling of about 43.4 GB
on this machine) and `TestNemotron35LightningReal_oracle` (the note says its 60 GB bf16 checkpoint is not on the machine). The gate also lists 3 first-run gates
with no confirmed prior result (`TestBailingHybridReal_gate`, which passes, and the two above; `v0.26.0`: 2) and warns that 79
ledger entries were confirmed before their gate last changed (`v0.26.0`: 78); neither blocks.

### Paths in the logs

The gate logs, provenance files and SDE summaries carry the home-directory paths of the machine they ran on (worktree, run
directory, models root), as the `v0.26.0` logs do. They are kept as written.

## Comparisons the gates did not make, run by hand

`TestQwen35ResidentParityCUDA` and `TestQwen35ResidentParityMetal` decode 128 fixed tokens on tiny checkpoints through the GPU's
resident runner and through the CPU, at the same weight quant, and hold three bars: drift (the first token's cosine minus the
worst) at most 0.02, a worst cosine of at least 0.95, and a replay after `Reset` with self-cosine at least 0.9999999. Argmax
agreement is printed but is not a bar. Two of their comparisons did not run in any gate at `a932c0499`:

- **The CUDA test skipped whole in the GPU gate.** Its first statement skips unless `GOINFER_DNET_PARITY_CUDA` is set, and the
  gate's `cuda-parity` cell (`cudaParityCell` in `cmd/gate/grade_gpu_cuda.go`) sets only `CGO_ENABLED=0`. The cell's JSON log
  reads the test's skip message, `qwen3.5 DeltaNet resident parity (set GOINFER_DNET_PARITY_CUDA=1)`, then
  `--- SKIP: TestQwen35ResidentParityCUDA (0.00s)`. The same cell definition was in force at `55e0d04a6`.
- **The Metal test's LFM2.5 row skipped** in the darwin deferred tests' `backend/metal` cell (`cells/test_backend_metal.log.gz`)
  and in the Metal device suite, where the test's other 23 rows pass: it reads `no qwen3_5 fixture at
  ../../decoder/testdata/lfm2-tiny (…): stat ../../decoder/testdata/lfm2-tiny/model.safetensors: no such file or directory`.
  The committed fixture is `testdata/lfm2-tiny` (`Lfm2ForCausalLM`).
- **Aion 1.0 Instruct has no row in either test.** Its only GPU-side coverage is Metal-against-Metal tests in the device suite.

All were run by hand at `a932c0499` on 2026-12-11, clean worktrees, under the exclusive timing lock, with no bar, fixture or flag
changed; the LFM2.5 and Aion runs pass each fixture through the test's `env` subtest. Every run passes. The notes and logs are in
`resident-parity-by-hand/` (CUDA at the top, `NOTE.md` and `provenance.txt`; Metal in `metal/`, with its own `NOTE.md`).

| run | machine, go | quant | worst cosine over 128 tokens | argmax agree | drift | log |
|---|---|---|---|---|---|---|
| the CUDA test with `GOINFER_DNET_PARITY_CUDA=1`, 23 subtests: 23 pass, 0 fail, 0 skip (16:46 PST) | RTX 2070 SUPER, go1.27.5 | int4; `qwen3_5-tiny` int8int8 | 0.981931 to 1.000000 | 117 to 128 of 128 | at most 0.0175 | `resident-parity.log` |
| LFM2.5 (`testdata/lfm2-tiny`) through the CUDA `env` subtest | RTX 2070 SUPER, go1.27.5 | int8int8 | 0.999952 | 128 | 0.0000 | `resident-parity-lfm2-env.log` |
| Aion (`decoder/testdata/aion-instruct-tiny`) through the CUDA `env` subtest (16:48 PST) | RTX 2070 SUPER, go1.27.5 | int8int8 | 0.999823 | 128 | 0.0002 | `resident-parity-aion-env.log` |
| LFM2.5 through the Metal `env` subtest (16:40 PST) | Apple M1 Pro, **go1.27.2** | int4 | 0.999950 | 128 | 0.0000 | `metal/lfm2-metal-parity.log` |
| Aion through the Metal `env` subtest (16:48 PST) | Apple M1 Pro, go1.27.5 | int4 | 0.999557 | 126 | 0.0003 | `metal/aion-metal-parity.log` |

Every replay after `Reset` read self-cosine 1.000000000. The four loosest CUDA families, all int4 against an int4 CPU arm:
`olmicro-tiny` (worst cosine 0.981931, 117 of 128, drift 0.0175 against the 0.02 bar), `qwen3_5_moe-tiny` (0.991248, 127 of
128, drift 0.0087), `lfm3-tiny` (0.991717, 121 of 128, drift 0.0079) and `olmoe-tiny` (0.997801, 126 of 128, drift 0.0022). The
Metal LFM2.5 run used go1.27.2, the workspace toolchain, where every other run here and every gate used go1.27.5. Each run is a
tiny fixture: the int8int8 runs are the quant the CUDA `env` subtest uses, not the quant the product serves these models at.

**Open question, not a finding.** The CUDA log prints `[resident] BuildResident declined (ok=false err=resident path declined:
cuda: layer 0: MoE experts are "int8"/"int8" — the resident MoE GEMVs are int4-only …) — continuing on the CPU/staged path`
once in the first subtest (`qwen3_5-tiny`, int8int8) and, byte for byte, in the LFM2.5 and Aion runs, none of which has MoE
experts. Each of those subtests then logged `resident decode path: cuda-resident (int8int8)` and passed the test's own
resident check. Where the line comes from was not traced.
