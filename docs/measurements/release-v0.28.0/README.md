# v0.28.0: the release gate's records at the candidate `56a31680b`

The records and logs for `RELEASING.md` step 8, Pre-flight step 10 and the §C1 parity sweep for v0.28.0. The candidate is
`56a31680b`, the head of `main` on 2026-12-25; the previous tag is `v0.27.0`. Nothing is tagged. Logs are in
`candidate-2675f6b7d/`, `candidate-5c39e20e4/` and `candidate-56a31680b/`, named by the commit each run was made at.

**Three commits, one set of records.** The gates first ran at `2675f6b7d`. The parity sweep there found Qwen3.8 detected as
Qwen 4, and #2105 fixed it: `5c39e20e4` differs in `chat/` and one changelog entry. The GPU gates cover `decoder/` and the
three backends, which did not change, so their records carry over. The deferred tests and the parity sweep were run again.
Then #2106 confirmed a pending gate and #2107 fixed an intermittent test: `56a31680b` differs from `5c39e20e4` in
`cmd/gate/parity.go`, `testdata/gate_ledger.json` and one test file. The parity record covers none of those and carries over.
The deferred tests were run once more. Superseded records are in each commit's `records/`, out of the folders the gate reads.
An earlier candidate, `2322abd8d`, has no record here; `docs/releases/v0.28.0-checklist.md` § 5 says why none of the three was
tagged.

| row | machine | made at | result | record |
|---|---|---|---|---|
| Metal GPU gate | Apple M1 Pro | `2675f6b7d` | **PASS**: 10 pass, 2 skip, 0 fail | `docs/measurements/gpu-gate/metal-20261224T230413Z-2675f6b7.json` |
| darwin deferred tests (`gate quick -full`) | Apple M1 Pro | `56a31680b` | **FAIL**, three reds, all accepted: 5,541 pass, 713 skip | `docs/measurements/quick-full/darwin-arm64-20261225T213655Z-56a31680.json` |
| CUDA GPU gate | amd64 Linux, RTX 2070 SUPER | `2675f6b7d` | **FAIL**: 12 pass, 1 skip, 4 failed verdicts, all accepted | `docs/measurements/gpu-gate/cuda-20261225T050959Z-2675f6b7.json` |
| linux deferred tests (`gate quick -full`) | amd64 Linux, RTX 2070 SUPER | `56a31680b` | **FAIL**, two reds, both accepted: 5,614 pass, 684 skip | `docs/measurements/quick-full/linux-amd64-20261225T215215Z-56a31680.json` |
| §C1 parity sweep | amd64 Linux, RTX 2070 SUPER | `5c39e20e4` | **BLOCKERS**: 101 required gates, 5 blockers, all accepted: 4 checkpoints absent, 1 load refused for memory; 0 required gates failed; 2 coverage gaps | `docs/measurements/parity-sweep/parity-20261225T192746Z-5c39e20e.json` |
| the CPU suites under Intel SDE (not a gate row) | amd64 Linux | `2675f6b7d` | one failure on each emulated CPU, a stale fixture file | none |
| the CUDA towers with the heavy tests on (not a gate row) | RTX 2070 SUPER | `2675f6b7d` | `ok`: 86 pass, 2 skip, 0 fail | none |
| the Metal device suite (not a gate row) | Apple M1 Pro | `2675f6b7d` | the same three failing tests as the darwin row, nothing else | none |

## The Mac's rows

One Apple M1 Pro with 16 GB (macOS 26.7.3), 2026-12-24 and 2026-12-25 (PST). The release candidate is `56a31680b`. It differs
from `2675f6b7d` in `chat/`, a changelog entry, the gate ledger and one `cmd/gate` map line, and a `serveapp` test; nothing
under a backend or `decoder/`. So the Metal GPU gate record at `2675f6b7d` carries over, and only the deferred-tests row was
run again each time a non-docs change landed (at `5c39e20e4`, then at `56a31680b`).
Every run used a fresh
detached worktree at its own commit (`git rev-parse HEAD` is that commit and `git status --short` is empty, recorded in each
provenance file) with the gitignored fixtures placed by `scripts/worktree_fixtures.sh`, go1.27.5 (`GOTOOLCHAIN` pinned to
go.mod's toolchain line) and models under `~/models` on the internal SSD. The runs went one after another under the
exclusive timing lock. An earlier chain at `2322abd8d` was stopped when `2675f6b7d` became the candidate; its logs are not
records for this release.

| row | at (PST) | result | record | log |
|---|---|---|---|---|
| Metal GPU gate (`go run ./cmd/gate gpu`, the heavy tier on) | 14:54:21 to 15:04:13 | **PASS**: 9 groups declared and reported; 10 pass, 2 skip, 0 fail; clean tree, heavy tier run | `docs/measurements/gpu-gate/metal-20261224T230413Z-2675f6b7.json` | `gate-gpu-metal.log`, `gate-gpu-metal.provenance.txt` |
| darwin deferred tests (`go run ./cmd/gate quick -full -base v0.27.0`), at `56a31680b`, 2026-12-25 | 12:43:14 to 13:36:55 | **RED**: 5,541 pass, 713 skip, **3 fail**; lint 23 of 23; goldens 71 passed, 21 skipped; clean tree | `docs/measurements/quick-full/darwin-arm64-20261225T213655Z-56a31680.json` | `candidate-56a31680b/`: `gate-quick-full.log`, `gate-quick-full.provenance.txt`, `cells/test_backend_metal.log.gz` |
| *superseded:* darwin deferred tests at `5c39e20e4`, 2026-12-25 | 07:46:02 to 08:37:43 | **RED**: 5,541 pass, 713 skip, **3 fail**; lint 23 of 23; goldens 71 passed, 21 skipped; clean tree | `candidate-5c39e20e4/records/darwin-arm64-20261225T163743Z-5c39e20e.json` | `candidate-5c39e20e4/`: `gate-quick-full.log`, `gate-quick-full.provenance.txt`, `cells/test_backend_metal.log.gz` |
| *superseded:* darwin deferred tests at `2675f6b7d`, 2026-12-24 | 15:04:21 to 15:56:55 | **RED**: 5,539 pass, 713 skip, **3 fail**; lint 23 of 23; goldens 71 passed, 21 skipped; clean tree | `candidate-2675f6b7d/records/darwin-arm64-20261224T235654Z-2675f6b7.json` | `gate-quick-full.log`, `gate-quick-full.provenance.txt`, `cells/test_backend_metal.log.gz` |
| Metal device suite (evidence, not a gate row) | 15:57:03 to 16:21:31 | **RED**: 1,648 pass, 6 fail (the same three tests, counting subtests), 0 device skips, 297 other skips | none | `metal-device-suite/verdict.log`, `metal-device-suite/provenance.txt` |
| the three failing tests alone, once each | 16:21:34 to 16:22:17 | all three fail again, with the same text | none | `rerun-metal-reds.log` (launcher: `rerun-metal-reds.sh`) |

Log names without a folder in the other rows are under `candidate-2675f6b7d/`.

In all three runs the deferred-tests row selected 186 cells: 179 ran, none replayed from the test cache, and 7 are the CUDA module's, which
does not build on darwin. Every test in three affected cells skipped (`apps/examples/chat`, `constrain [checkpoint]`,
`internal/runtime/whisper [checkpoint]`); a skip is not a pass. The Metal gate's two skips are the clean-GPU check (no
`nvidia-smi`; Activity Monitor was not checked by hand) and the 34 Linux-only CI hygiene steps. `chain.sh` ran the three
launchers, `run-relgate-gpu-mac.sh`, `qf-mac.sh` and `run-device-suite-mac.sh`, one after another.

### The three reds: stale expectations after MA8 (a stale golden and two stale tests)

The deferred-tests rows at `5c39e20e4` and `56a31680b` have the same three reds as the one at `2675f6b7d`, with the same
failure text, and no other; they were not rerun alone again. All three are in `backend/metal`, fail in the deferred-tests row and the device suite, and fail again on every
single-test rerun, so none is intermittent. The failing test `TestMetalNativeMoEKernels_allFormats/mxfp4` of the v0.27.0
row passed here.

- **`TestOptionPathMetal_prefillChunk` (chunk 8, 16 and 32):** `optiongrid_metal_test.go` fails with "the resident does not
  report its 32-token kernel floor (caps {... KernelFloor:16 ...})". The test requires `KernelFloor == 32`; the int8int8
  resident now reports 16.
- **`TestKV2_recordedClassIsTheClassThatRan`:** row 0 recorded "fast", want "exact". Its
  30-token prompt was written to sit under a 32-token floor; under a floor of 16 it takes the batched pass.
- **`TestPrefillDispatch_sequencesHoldTheGolden`:** 60 lines differ from `testdata/metal_prefill_dispatch.arm64.txt.gz`.
  The changed entries are int8int8 default-floor rows, for example `smollm3-tiny int8int8 default-floor` from
  `dispatch=135` over 3 command buffers to `dispatch=46` over 1 (the whole prompt now goes through the batched pass).
- **Reading:** commit `b46cd7db4` (2026-12-23, "native int8 prompts take the batched pass from 16 tokens (MA8)", after
  `v0.27.0`) moved the native-int8 batched floor from 32 to 16. It changed `backend.go` and `batch.go` and added tests,
  but not these two tests or the golden. The class is **stale golden and stale test expectations**, not a product defect
  that this evidence shows; whether the new floor's output is right is what the MA8 records, not this run, decide. Nothing
  was regenerated or fixed here. Main CI does not run these device tests, which is why it was green.

**Load during the run at `56a31680b`.** A dry run of `gate release`, with lints and small tests, ran beside it on the same machine for
about two minutes near its start. The result is the same three reds with the same text, and no other test failed.

## The Linux CUDA box's rows

### Which record is from which commit

The release candidate moved twice on 2026-12-25: from `2675f6b7d` to `5c39e20e4`, then to `56a31680b`.

- `5c39e20e4` merges #2105, which differs from `2675f6b7d` only under `chat/` and `changelog.d/`: Qwen3.8's template is no
  longer detected as Qwen 4. The deferred tests and the parity sweep exercise `chat/`, so both were run again there.
- `56a31680b` merges #2106 and #2107, which differ from `5c39e20e4` only in `cmd/gate/parity.go` and
  `testdata/gate_ledger.json` (gate bookkeeping for `TestBailingHybridReal_gate`) and in
  `internal/app/serveapp/handler_kv_test.go` (a test-only fix for the intermittent `TestNewHandler_runsTheIdleDemoter`). The
  deferred tests were run again at `56a31680b`.
- Nothing under the backends, the decoder or aikit changed after `2675f6b7d`, and no parity-hashed file changed after
  `5c39e20e4`. So `gate gpu-records` at `56a31680b` still judges the GPU gate record from `2675f6b7d`, with the towers and SDE
  evidence beside it, and the parity sweep at `5c39e20e4` carries over.

| row | commit | record | status |
|---|---|---|---|
| CUDA GPU gate | `2675f6b7d` | `docs/measurements/gpu-gate/cuda-20261225T050959Z-2675f6b7.json` | current: carries over to `56a31680b` |
| CUDA towers, heavy tests on (evidence) | `2675f6b7d` | none | current: carries over |
| CPU suites under Intel SDE (evidence) | `2675f6b7d` | none | current: carries over |
| §C1 parity sweep | `5c39e20e4` | `docs/measurements/parity-sweep/parity-20261225T192746Z-5c39e20e.json` | current: carries over to `56a31680b` |
| linux deferred tests (`gate quick -full`) | `56a31680b` | `docs/measurements/quick-full/linux-amd64-20261225T215215Z-56a31680.json` | current |
| linux deferred tests | `5c39e20e4` | `candidate-5c39e20e4/records/linux-amd64-20261225T165546Z-5c39e20e.json` | **superseded** by the `56a31680b` run; kept as written |
| linux deferred tests | `2675f6b7d` | `candidate-2675f6b7d/records/linux-amd64-20261225T000519Z-2675f6b7.json` | **superseded**; kept as written |
| §C1 parity sweep | `2675f6b7d` | `candidate-2675f6b7d/records/parity-20261225T023809Z-2675f6b7.json` | **superseded** by the `5c39e20e4` run; kept as written |

Each candidate's logs are in its own folder: `candidate-56a31680b/`, `candidate-5c39e20e4/` and `candidate-2675f6b7d/`. A
`SUPERSEDED.md` in each of the last two says which of its logs are superseded.

### The rerun at `56a31680b`

The rerun is from 2026-12-25 (PST), on the same machine, driver and toolchain. It used a fresh detached worktree at
`56a31680b`, clean at its start and end, with the fixtures placed the same way (218 copied, 28 cloned, 6 symlinks), and ran
alone under an exclusive hold of the timing lock (`chain-locked.sh`).

**The fixture script placed the main checkout's stale Mixtral reference, so it was regenerated before the run**, the documented
way.
- The placed copy was dated 2026-06-17 07:21 PDT, 11,010 bytes, sha256 `e22041fb…`.
- The command, run in the worktree's `decoder/` at 12:43 PST, was the same as at `5c39e20e4`:
  `GOWORK=off go generate -x -run 'refforward.*mixtral-tiny ' ./`.
- The result is 10,508 bytes, sha256 `b1331aa2…`, the same file as at `5c39e20e4`. The tracked golden was rewritten byte for
  byte, and `git status --short` stayed empty.
- `TestMixtral_forwardParity` alone passed with cosine 0.9999999999999887, and passed in the run.
- The logs are in `candidate-56a31680b/mixtral-refresh/`.

| row | at (PST) | result | record | log |
|---|---|---|---|---|
| linux deferred tests (`go run ./cmd/gate quick -full -base v0.27.0 -timeout 120m`) | 12:43:50 to 13:52:15 | **RED**: 5,614 pass, 684 skip, **2 fail**; 193 cells, 189 ran, none replayed from the test cache, 4 not runnable here; lint 23 of 23; goldens 89 passed, 3 skipped, 0 failed; clean tree | `docs/measurements/quick-full/linux-amd64-20261225T215215Z-56a31680.json` | `candidate-56a31680b/gate-quick-full-linux.log`, `.provenance.txt` |

**That is what was expected.** The two reds are `TestPrefillLaunch_sequencesHoldTheGolden` and
`TestKernelLocalMemoryCensus`, with the same failure text and the same reading as at `2675f6b7d` (below).
`TestSmall_keepsTheWindowsPagesOffHugePages`, red once at `5c39e20e4` and then 21 of 21 passes alone, passed (0.10 s). The
maintainer had accepted it on 2026-12-25 on the condition that it passed alone; the judged record does not need that acceptance. `TestNewHandler_runsTheIdleDemoter`
and `TestMixtral_forwardParity` passed.

### The reruns at `5c39e20e4`

The deferred-tests row below is **superseded** by the rerun at `56a31680b` above; the parity sweep carries over.

The reruns are from 2026-12-25 (PST), on the same machine, driver and toolchain as the runs at `2675f6b7d` (below). They used
a fresh detached worktree at `5c39e20e4`, clean at each run's start and end, with fixtures placed the same way (218 copied, 28
cloned, 6 symlinks). The two runs went one after the other in one exclusive hold of the timing lock (`chain-locked.sh`).

**The Mixtral full-logits reference was regenerated in the worktree before the runs**, by the command the tree documents for it.
The `mixtral-tiny` `//go:generate` line in `decoder/refforward_goldens_test.go` writes both the tracked golden and
`-full-out ../testdata/mixtral_forward_full.json`.
- The command, run in the worktree's `decoder/` at 07:46 PST: `GOWORK=off go generate -x -run 'refforward.*mixtral-tiny ' ./`.
  It ran `refforward@v0.6.0 decode -ckpt ../testdata/mixtral-tiny … -full-out ../testdata/mixtral_forward_full.json`.
- The old file: 2026-06-17 07:21 PDT, 11,010 bytes, sha256 `e22041fb…`. The new file: 10,508 bytes, sha256 `b1331aa2…`.
- The tracked `testdata/mixtral_forward_golden.json` was rewritten byte for byte (sha256 `af313e45…` before and after), and
  `git status --short` stayed empty.
- `TestMixtral_forwardParity` alone afterward passed with cosine 0.9999999999999887.
- The logs, the old file's `stat` and the check are in `candidate-5c39e20e4/mixtral-refresh/`.

| row | at (PST) | result | record | log |
|---|---|---|---|---|
| **superseded:** linux deferred tests (`go run ./cmd/gate quick -full -base v0.27.0 -timeout 120m`) | 07:46:57 to 08:55:47 | **RED**: 5,613 pass, 684 skip, **3 fail**; 193 cells, 189 ran, none replayed from the test cache, 4 not runnable here; lint 23 of 23; goldens 89 passed, 3 skipped, 0 failed; clean tree | `candidate-5c39e20e4/records/linux-amd64-20261225T165546Z-5c39e20e.json` | `candidate-5c39e20e4/gate-quick-full-linux.log`, `.provenance.txt` |
| §C1 parity sweep (`REALCKPT=1 go run ./cmd/gate parity`, not narrowed) | 08:55:47 to 11:27:47 | **BLOCKERS**: 101 required gates, **5 blockers, 0 failed** (4 not evaluated because the asset is absent, 1 failure outside every gate list), 2 coverage gaps. `./decoder/ ./tokenizer/`: 1,478 pass, 74 skip, 0 fail in 50 min; the real-checkpoint cell: 50 pass, 14 skip, 1 fail in 1 h 41 min; clean tree | `docs/measurements/parity-sweep/parity-20261225T192746Z-5c39e20e.json` | `candidate-5c39e20e4/parity-sweep.log`, `.provenance.txt` |
| the new red alone, once and 20 times (evidence) | 11:28 to 11:29 | 1 of 1 and 20 of 20 pass | none | `candidate-5c39e20e4/reruns/` |

**What was expected, and what happened.** All of it happened as expected except one new red in the deferred tests.
- **Deferred tests.** Two reds are the same as at `2675f6b7d`: `TestPrefillLaunch_sequencesHoldTheGolden` and
  `TestKernelLocalMemoryCensus`, with the same failure text and the same reading (below). `TestMixtral_forwardParity` passes,
  as expected after the refresh.
- **The new red is `TestSmall_keepsTheWindowsPagesOffHugePages` (`internal/runtime/thp`).**
  - The failure text: "a buffer touched inside the window holds 2048 KiB of huge pages", exactly one 2 MiB transparent huge
    page.
  - It passed at `2675f6b7d` on this machine the day before. Its package has not changed since `a9e32e39b` (2026-11-27), and
    `5c39e20e4` changes only `chat/`.
  - Run alone it passed once, then 20 of 20 (`reruns/thp-count1.log`, `reruns/thp-count20.log`), with the host's settings
    recorded beside them: transparent huge pages `[always]`, defrag `[defer+madvise]`, `khugepaged` defrag on.
  - In the gate it ran in a cell beside other cells, not alone. The test reads the huge pages of the whole mapping that holds
    the buffer.
  - Reading: an intermittent, environment-dependent result of the host's huge-page state during the parallel run, not a
    product change. It did not reproduce.
- **Parity.** **`TestQwen38Real_gate` passes**. The sweep's line is `qwen3.8-dense TestQwen38Real_gate ✅ pass`, and the
  test's own is `--- PASS: TestQwen38Real_gate (518.00s)`, after "qwen3.8-27b int4: 96 tokens, distinct-trigram 0.790".
  `TestMixtral_forwardParity` and `TestBailingHybridReal_gate` pass. The five blockers are the ones expected:
  - the host fit guard's refusal of `TestNemotron3NanoMoEReal_gate`, with the same text as before;
  - the four gates whose checkpoints are absent from `~/models`: `TestLlama4Real_gate`, `TestCohereAyaReal_gate`,
    `TestCohere2R7bReal_gate` and `TestQwen2MoeReal_oracle`.

  The two coverage gaps are the same two.

## The runs at `2675f6b7d`

The deferred-tests row and the parity sweep below are **superseded** by the reruns above. The GPU gate, the
towers run, the SDE run and the solo reruns carry over.

One amd64 Linux machine: an AMD Ryzen 9 5900XT (16 cores, 32 threads), 62 GB of RAM, and an NVIDIA GeForce RTX 2070 SUPER
(8 GB) on driver 620.70.06, the driver the CUDA device goldens are anchored to. The runs are from 2026-12-24 (PST). Every run
used one detached worktree at `2675f6b7d`. `git rev-parse HEAD` is that commit and `git status --short` is empty at each run's
start and end; both are recorded in each provenance file. The gitignored fixtures were placed by `scripts/worktree_fixtures.sh`:
218 copied, 28 cloned (btrfs reflinks, so no new disk space) and 6 kept as symlinks (`fixtures.summary.txt`). The toolchain was
go1.27.5 (`GOTOOLCHAIN` pinned in `cuda-launchers/env.sh`), and models were read from `~/models` on the NVMe drive.

The five rows and the reruns went one after another, each under an exclusive hold of the timing lock. The rows ran in one
hold (`chain-locked.sh` runs `chain.sh`). The reruns ran in a second hold (`rerun-locked.sh` runs `run-reruns.sh`), which
waited behind the machine's scheduled 10-minute CUDA device-suite job (21:47 to about 22:06). The launchers are in
`cuda-launchers/`.

**The `.giw` cache format did not move.** `giwcodec.Version` is 19 at `v0.27.0` and at `2675f6b7d`, so this box's hand-built
bundles were not rebuilt and there is no rebuild log.

| row | at (PST) | result | record | log |
|---|---|---|---|---|
| **superseded:** linux deferred tests (`go run ./cmd/gate quick -full -base v0.27.0 -timeout 120m`) | 14:56:01 to 16:05:19 | **RED**: 5,611 pass, 684 skip, **3 fail**; 193 cells, 189 ran, none replayed from the test cache, 4 not runnable here (the Metal module); lint 23 of 23; goldens 88 passed, 3 skipped, 1 failed; clean tree | `candidate-2675f6b7d/records/linux-amd64-20261225T000519Z-2675f6b7.json` | `candidate-2675f6b7d/gate-quick-full-linux.log`, `.provenance.txt` |
| **superseded:** §C1 parity sweep (`go run ./cmd/gate parity`, `REALCKPT=1`, not narrowed by `GATE_RUN`) | 16:05:19 to 18:38:10 | **BLOCKERS**: 101 required gates, **7 blockers** (2 failed, 4 not evaluated because the asset is absent, 1 failure outside every gate list), 2 coverage gaps. `./decoder/ ./tokenizer/`: 1,477 pass, 74 skip, 1 fail in 50 min; the real-checkpoint cell: 49 pass, 14 skip, 2 fail in 1 h 42 min; clean tree | `candidate-2675f6b7d/records/parity-20261225T023809Z-2675f6b7.json` | `candidate-2675f6b7d/parity-sweep.log`, `.provenance.txt` |
| CUDA GPU gate (`go run ./cmd/gate gpu`, heavy tier on, through `docs/measurements/gate-gpu-night-2026-10-06/run-gate-gpu.sh`) | 18:38:10 to 21:10:03 | **FAIL**: 10 groups declared and reported; 12 pass, 1 skip, **4 fail**; the heavy tier ran 998 tests and skipped 80; clean tree | `docs/measurements/gpu-gate/cuda-20261225T050959Z-2675f6b7.json` | `gate-gpu-cuda.log`, `gate-gpu-cuda.provenance.txt` |
| the CUDA towers with the heavy tests on (evidence, not a gate row): `GOINFER_HEAVY_TESTS=1 go test -count=1 -tags 'cuda goinfer_testhooks' -v ./backend/cuda/internal/towers/` | 21:10:03 to 21:18:32 | `ok`: 86 pass, 2 skip, 0 fail, counting subtests (59, 2, 0 top-level) | none | `towers-heavy/towers-heavy.log`, `towers-heavy/provenance.txt` |
| Pre-flight step 10, the CPU suites under Intel SDE 10.13.1 (evidence, not a gate row) | 21:18:32 to 21:46:58 | **one unexpected failure, the same on every emulated CPU**: `TestMixtral_forwardParity` (see below). Registered recipe: `linalg` 223 / 206 / 206 pass, 0 fail on hsw / icx / spr; decoder 179 / 178 / 178 pass, 1 fail each. The GGUF K-quant leg (`-run ^TestGGUF_`): decoder 17 pass on each, `linalg` as above; 0 fail and 0 timeouts | none (`gate release` has no SDE row) | `sde/` (`summary.txt`, `summary-kquant.txt`, the per-CPU logs, `provenance.txt`) |
| each red alone, once, plus a `GOINFER_CUDA_FAST_PREFILL=0` arm for two of them (evidence, not a gate row) | 22:06:52 to 22:26:12 | every red reproduces alone; with `GOINFER_CUDA_FAST_PREFILL=0`, `TestKV8Real_cutEqualsUninterrupted` and `TestOP6C_q4kPassBitIdentity` **pass** | none | `reruns/` (`summary.txt`, one log per run with its provenance and command) |

The SDE run built the decoder test binary at the candidate and `linalg` from an aikit worktree at `v2.4.0`, the version
`go.mod` pins (commit `f2576907c`, named in `sde/provenance.txt`).

A desktop session was logged in throughout. `kwin_wayland` held a CUDA context of 117 MiB, 542 MiB of the card was in use by
others at the start of every run, and `loginctl` listed 7 or 8 sessions. In the GPU gate's drain group, `TestAllocFloor` and
`TestMoERouteDemandThreshold` skipped themselves on that context, as at `v0.27.0`, and the gate prints the group as PASS.

**`TestBailingHybridReal_gate` ran in the parity sweep and passed.** The gate still lists it as a first run with no confirmed
prior result.

### The reds at `2675f6b7d`

Each red below was read from the per-test JSON logs and run once more alone, in the gate cell's own tags and environment
(`reruns/`). Every one reproduced with the same failure text.

- **`TestPrefillLaunch_sequencesHoldTheGolden` (`backend/cuda`; red in the deferred tests and in the GPU gate's resident-parity
  group): a stale golden.** The failure text: "the prefill launch sequences differ from
  testdata/cuda_prefill_launch.amd64.txt.gz in 77 line(s)". It also says "36 call(s) launch a pipeline that is no Pipeline field
  of cudaResident, so the golden cannot name it". Every changed line is the tiny Inkling 2 GGUF fixture
  (inkling2-loop-tiny, not committed):
  where the golden reads "Inkling 2 visits run sequentially", this build reads "Inkling 2 batches text prompts only" or runs a
  batched pass. `9fac6ec9e` (IS11, 2026-12-23, "CUDA batched prefill and recurrent KV checkpointing for Inkling 2") changed
  that behavior. The golden last changed at `2a30c93cc` (2026-12-22), before it. CI has no GPU, so the test does not run there.
- **`TestKernelLocalMemoryCensus` (`backend/cuda`; red in both places as well): a stale pinned set.** The failure text:
  "PINNED: ink2_conv_win_update declares 32 B/thread of local memory and is not in the pinned set — a NEW deferred reservation
  exists that nothing has measured". The kernel came in with the same commit, `9fac6ec9e`. The census reads the committed PTX,
  so the result does not vary from run to run.
- **`TestMixtral_forwardParity` (`decoder`; red in the deferred tests' goldens cell, in the parity sweep and under SDE on all
  three CPUs): a stale gitignored fixture on this machine, not the product.** The failure text: "full cosine = 0.13662306,
  want ≥ 0.99990000". On the same run the argmax (322), the sampled logits and the top-k logits all match the committed golden
  (largest difference 0.00000).
  - The cosine is taken against a full-logits dump, mixtral_forward_full.json, which is a local file and not committed. The copy the fixture script placed
    from this machine's main checkout dates from 2026-06-17.
  - The tracked `testdata/mixtral-tiny` checkpoint and its golden were re-pinned at `b9453ffa4` (PT5d, 2026-12-15:
    `num_key_value_heads` 8 → 2), so the old full-logits dump describes a different model.
  - When the file is absent, as in CI, the test computes no cosine and asserts nothing about it.
  - The file was not touched for these runs. It was regenerated for the reruns at the later commits.
- **`TestQwen38Real_gate` (the parity sweep's real-checkpoint cell): a product defect: Qwen3.8 was taken for Qwen 4.**
  The failure text: `chat template detected as "qwen4", want chatml`. The model's 96 generated tokens are coherent
  (distinct-trigram 0.790), and the prompt-id assertion passes.
  - `chat.Detect` now gives the Qwen 4 encoding any template that contains `<|im_start|>` and "Reasoning effort is set to "
    (`chat/qwen4.go:isQwen4Meta`). Qwen3.8's template contains both.
  - The change came in with the Qwen 4 chat encoding, `8d0abfb30` to `6180c05f5` (2026-12-15).
  - It was fixed before the tag by #2105, which is why the candidate moved to `5c39e20e4`.
- **`TestNemotron3NanoMoEReal_gate` (the parity sweep, from the catch-all of failing tests that are in no gate list): an
  environment limit.** The host fit guard refused the load: "needs ~29.87 GiB resident at quant int8 + 12.00 GiB KV + 20.22
  GiB reading … Loading it would page to swap rather than run, so it was NOT loaded". At `v0.27.0` its GGUF was not on this
  machine and the test skipped. The GGUF is in `~/models` now, and a fit refusal makes the test fail rather than skip.
- **Four required gates not evaluated, their checkpoints absent from `~/models`.** They are `TestLlama4Real_gate`
  (`llama4-scout-gguf`, 37 GB), `TestCohereAyaReal_gate` (`aya-expanse-8b`, 15 GB), `TestCohere2R7bReal_gate` (`command-r7b`,
  15 GB) and `TestQwen2MoeReal_oracle` (`qwen15-moe-a27b`, 27 GB).
  - All four passed on this machine at `v0.27.0`. Their checkpoints have since been removed from `~/models` and are still in
    the model archive.
  - Copying them back is 94 GB against the 43 GB free on the drive, so they were not copied.
  - The maintainer has decided that they are recorded as not evaluated for `v0.28.0`.
- **`TestKV8Real_cutEqualsUninterrupted` (the GPU gate's heavy tier, `cuda-heavy-small`): a test that predates a default
  change; it passes with the fast prefill kernels off.**
  - It loads `~/models/qwen3.5-0.8b` (`Qwen3_5ForConditionalGeneration`, a Gated-DeltaNet hybrid whose attention layers have
    head dim 256) at int4 and prefills 3,000 tokens in passes of 2,048 rows.
  - The failure text: "FAIL: the cut changes a real model's numbers beyond 1e-3 or its arg-max in: [cut [64], restore at 64
    (cut [64]), cut [64 1152 2368], restore at 2368 (cut [64 1152 2368])]". Every cut whose first segment is at least 960 rows
    stays bit-identical.
  - **With `GOINFER_CUDA_FAST_PREFILL=0` the test passes**, every cut bit-identical (`reruns/kv8-fastprefill0.log`).
  - `b993ee02c` (2026-12-14, "the fused attention at head dim 256 is part of the default attention lever") put this model's
    attention on the fused kernel above the 512-token floor. A 64-row first segment therefore runs the exact kernel and the
    rest runs the fused one, which is not bit-identical by design.
  - It passed at `v0.27.0`, before that commit.
- **`TestOP6C_q4kPassBitIdentity` (`cuda-heavy-small`): the same reading, for a different default change.**
  - It loads Phi-3-mini 4k (`Phi-3-mini-4k-instruct-q4.gguf`) at `q4k`.
  - The failure text: "3270528 logits compared over 3 prompts x [128 3900] depths x 17 rows; 51 rows differ". All 51 differing
    rows are at depth 3,900; depth 128 is identical, and every differing row keeps its argmax.
  - **With `GOINFER_CUDA_FAST_PREFILL=0` the test passes, 0 rows differ** (`reruns/op6c-fastprefill0.log`).
  - `fe68d26a7` (2026-12-14, PF7, "CUDA q4k fast prefill on by default") made the `q4k` lane's fast prefill the default above
    512 tokens. It passed at `v0.27.0`, before that commit.
- **`TestKSO1C_sidecarCarriesNative` (`cuda-heavy-small`): a test that relies on the old default.**
  - The failure text: "serve's load opened …/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf; want the .k56 cuda sidecar, never
    …/qwen2.5-coder-0.5b-instruct-q4_k_m.q4k.cuda.v19.giw". The test asks for `Quant: "q4k"`, not `--quant int4`, and expects
    serve's load to take the sidecar.
  - `a24c6e54e` (2026-12-18, "a Q4_K .gguf loads directly at q4k on Metal and CUDA by default") made that load open the
    `.gguf` directly. `b1dff0862` (the same day) takes the sidecar only when the direct load does not fit. The run's own log
    says so: "loading qwen2.5-coder-0.5b-instruct-q4_k_m.gguf directly at --quant q4k".
  - The rest of the test's check holds: 12 native weights, the same device weight bytes both ways, and 8 positions
    bit-identical.
- **The GPU gate's heavy-tier partition (two failing verdicts): gate bookkeeping.** "3 test(s) fit no group":
  `TestQwenASR_cudaLayersMatchTheCPU` and `TestAudioTurn_realLogits` name `qwen3-asr-0.6b` (the second also
  `voxtral-mini-3b-2507`), and `TestGGUFPagesDroppedAfterResidentUpload` names `qwen15`. No `heavyFamilies` row classifies
  those checkpoints (`cmd/gate/heavy_groups.go`). The same three tests make "heavy tier split does not reconcile" fail, as
  "missing" from every process. **These three tests ran in no heavy group at this record**, so it says nothing
  about what they check.

### Coverage gaps and skips at `2675f6b7d`

- **The parity sweep's two coverage gaps** are the same two as at `v0.27.0`: `TestQwen3NextReal_oracle` and
  `TestNemotron35LightningReal_oracle`, required gates whose asset has never been built on this machine.
- **Heavy groups that skipped whole.**
  - Only `flint` (1 test) skipped for an absent checkpoint: `~/models/Flint-Q4_K_M.gguf` is not on the machine, nor in the model
    archive.
  - The other three skipped for an environment variable the gate does not set, not for a missing checkpoint:
    - `qwen1.5-moe` (1 test) and `deepseek-v2-lite` (1 test): `TestKV4bGate_*` reads "set GOINFER_CUDA_FLASH_DECODE=16: both
      arms run the production decode lane".
    - `qwen3.5-9b` (4 tests): the same message for `TestKV4bGate_Q359`, and "set SP2_OUT" for `TestSP2_*`.
  - Of those three groups' checkpoints, `qwen3.5-9b` (19 GB) is in `~/models` and `qwen15-moe-a27b` (27 GB) is not;
    `deepseek-v2-lite` is in `~/models` as a symbolic link into the model archive. Its tests read it only for correctness
    checks; no timed run read it.
- **Process memory in the GPU gate's heavy tier.** The `gemma4-26b` group peaked at 603 MB of process swap with VmHWM 58,586 MB
  (`v0.27.0`: 84 MB). The `kernels` group peaked at 738 MB, `gemma3-4b` at 194 MB and `small` at 10 MB; every other group that
  ran read 0 MB. None of these is a gate verdict.
- **KV10.** The gate notes that both depths moved from the frozen text's recorded reading. Depth 3,900: minimum cosine 0.992860
  (recorded 0.993464), mean KL 1.303e-02 (recorded 1.491e-02). Depth 65,536: 0.988369 (recorded 0.985323), mean KL 8.593e-03
  (recorded 1.241e-02). The gate prints these as notices, not failures.
- **Deferred tests.** The 684 skips break down as `missing-fixture` 10, `no-gpu-device` 14, `heavy-model` 438,
  `integration-env` 138 and other 84 (`v0.27.0`: 658 skips; 9, 14, 417, 133, 85). Three cells are printed UNVERIFIED because
  every test in them skipped: `backend/cuda [walkers]`, `constrain [checkpoint]` and `internal/runtime/whisper [checkpoint]`.
- **Towers by hand.** The two skips are `TestS17LeverA_wholeTower` and `TestSiglipCUDA_speed`, measurements that run only with
  `GOINFER_MEASURE_TESTS=1`, as at `v0.27.0`.
- **The GPU gate's one skip** is its own: 28 CI hygiene steps that run only on darwin.

### Paths in the logs

The gate logs, provenance files, rerun logs and SDE summaries carry the home-directory paths of the machine they ran on
(worktree, run directory, models root), as the earlier releases' logs do. They are kept as written. The gzipped per-test JSON
logs of the cells that went red are in `quick-red-cells/`, `parity-red-cells/` and `gpu-red-cells/`; the other per-test JSON
logs stay on the machine.

## What is not here

The Metal device suite's raw `go test -json` stream (6 MB) is left out, as at `v0.27.0`; its verdict and provenance are here.
Logs named `.gz` were compressed for this folder and are otherwise as written.
