# v0.26.0: the release gate's records at the candidate `bfce89962`

What has been read so far for `RELEASING.md` step 8, on one Apple M1 Pro with 16 GB (macOS 26.7.3), 2026-11-28. The Linux
CUDA box's rows at `7bc339c77` (its GPU gate, its deferred-tests row, the parity sweep and the SDE goldens) are in the section
of that name below. Nothing is tagged.

**The candidate moved to `7bc339c77` on 2026-11-28** (it was decided that day to take two fixes before the tag: pull request
#1462, the test-helper fix for the red below, and #1461, the `constrain` review fixes). Both Mac rows were run again there and
are green; the logs are in `candidate-7bc339c77/`.

| row at `7bc339c77` | at | result | record |
|---|---|---|---|
| Metal GPU gate, the heavy tier on | 09:58:10 to 10:05:11 PST | **PASS**: 10 pass, 2 skip, 0 fail (the same two skips as below) | `docs/measurements/gpu-gate/metal-20261128T180510Z-7bc339c7.json` |
| darwin deferred tests (`go run ./cmd/gate quick -full -base v0.25.0`, go1.27.4) | 10:05:18 to 10:53:16 PST | **GREEN**: 4,215 pass, 675 skip, 0 fail; lint 25 of 25; goldens 43 passed, 21 skipped | `docs/measurements/quick-full/darwin-arm64-20261128T185316Z-7bc339c7.json` |

In the second row 88 cells ran, 60 replayed from the test cache and 7 are the CUDA module's, not runnable on darwin. Every test
skipped in one cell, `constrain [checkpoint]` (two heavy-tier cost measurements). `apps/examples/embed` is no longer such a
cell. A skip is not a pass.

## The Linux CUDA box's rows at `7bc339c77`

One AMD Ryzen 7 3700X (16 threads, 62 GB) with an RTX 2070 SUPER 8 GB, NVIDIA driver 595.112.07, Linux 7.3 (Fedora 44 base),
2026-11-28. Every run used a clean detached worktree at `7bc339c77` with the gitignored fixtures placed by
`scripts/worktree_fixtures.sh`, go1.27.4 (`GOTOOLCHAIN` pinned to go.mod's toolchain line) and models under `~/models` on the
local NVMe. The runs went one at a time under the exclusive timing lock. A desktop session was logged in throughout, so
`kwin_wayland` held a 16 MiB CUDA context. The launchers are in `candidate-7bc339c77/cuda-launchers/`.

| row at `7bc339c77` | at (PST) | result | record | log |
|---|---|---|---|---|
| CUDA GPU gate (`go run ./cmd/gate gpu`, the heavy tier on) | 13:33:21 to 16:34:54 | **FAIL**: 13 pass, 1 skip, **1 fail**. The fail is one test, `TestResidentDrafter_blockParity`, a test-seam bug (below) | `docs/measurements/gpu-gate/cuda-20261129T003454Z-7bc339c7.json` | `candidate-7bc339c77/gate-gpu-cuda.log` |
| linux deferred tests (`go run ./cmd/gate quick -full -base v0.25.0 -timeout 120m`, cgo on) | 16:35:00 to 17:49:49 | **GREEN**: 4,312 pass, 631 skip, 0 fail; 160 cells, 156 ran, 4 not runnable here (the Metal module); lint 25 of 25; goldens 61 passed, 3 skipped | `docs/measurements/quick-full/linux-amd64-20261129T014949Z-7bc339c7.json` | `candidate-7bc339c77/gate-quick-full-linux.log` |
| §C1 parity sweep (`go run ./cmd/gate parity`, `REALCKPT=1`) | 17:49:49 to 20:45:18 | **PASS**: all 95 required gates green, 0 blockers, 2 coverage gaps (the two never-built assets, as at v0.25.0). `./decoder/ ./tokenizer/` 1,359 pass, 72 skip, 0 fail in 1 h 9 min; the real-checkpoint cell 48 pass, 10 skip, 0 fail in 1 h 46 min | `docs/measurements/parity-sweep/parity-20261129T044518Z-7bc339c7.json` | `candidate-7bc339c77/parity-sweep.log` |
| Pre-flight step 10, the CPU suites under Intel SDE 10.13.1 | 20:45:19 to 21:23:02 | **no unexpected failure**. Registered recipe: `linalg` 172 / 163 / 163 pass (hsw / icx / spr), decoder 137 / 136 / 136 pass, 0 fail, 0 timeouts. Extra GGUF K-quant leg (`-run ^TestGGUF_`): 17 pass on each CPU model | none (`gate release` has no SDE row) | `candidate-7bc339c77/sde/` (`summary.txt`, `summary-kquant.txt`, the per-CPU logs, `provenance.txt`) |

**The desktop's CUDA context cost two drain-group tests.** The gate prints the drain group as PASS (4 tests), but with
`kwin_wayland`'s context alive only `TestA10ReportingGap` and `TestA10FloorIsPerProcessOrPerDevice` ran (and passed).
`TestAllocFloor` and `TestMoERouteDemandThreshold` skipped themselves on the foreign context, as designed. A run with the desktop
stopped would cover them. A skip is not a pass.

The quick row takes `-timeout 120m` because v0.25.0's linux decoder cells outran the default 45-minute budget
(`docs/measurements/release-v0.25.0/quick-full-linux/`). Here no cell came near it. The SDE binaries are a decoder test
binary built at `7bc339c77` with go.mod's aikit v1.82.0, and aikit's `linalg` test binary built at its `v1.82.0` tag.

### The one red: `TestResidentDrafter_blockParity` (test bug)

The test fails with "CPU reference: decoder: *decoder.DFlashDrafter has no DraftBlock", in the heavy tier's `qwen3-4b` group.
It failed identically in the aborted first run, so it is deterministic. Pull request #1410 (`35429867c`, "SZ16 Wave 1 (paging)
+ Wave 2 (blockdraft)") moved the block drafter's trunk to `internal/runtime/blockdraft`, where `BlockTrunk.DraftBlock` takes a
`cpuengine.Backend`. The test seam `decoder.DraftBlockCPUForTest` (`decoder/testhooks.go`) still type-asserts
`DraftBlock(decoder.Backend, …)`, a different interface type, so the assertion can never succeed. `FuseContextCPUForTest`
has the same defect but no caller. Production code does not go through the seam. The CUDA half of the test ran (the resident
drafter returned its block); only the CPU reference could not be called.

**So the CUDA block drafter's parity against the CPU is unchecked at this candidate.** The record is
`docs/measurements/gpu-gate/cuda-20261129T003454Z-7bc339c7.json`, and the failing test is `TestResidentDrafter_blockParity`
(`backend/cuda/drafter_test.go`). A drafter only proposes tokens that the target verifies, so a wrong drafter costs acceptance
rate (speed), not greedy output. The maintainer chose to accept it for v0.26.0 and fix the seam after the tag. The acceptance
entry is his to add.

**The fix, checked outside any gate.** The two-line change in `candidate-7bc339c77/seam-overlay/testhooks.diff` asserts
`cpuengine.Backend` in both seams. It was applied only through `go test -overlay`; the tree at `7bc339c77` and its records are
untouched. With it, the test passes at the candidate: worst row cosine 0.997278 over 16 rows against its 0.99 bar (21:46 PST,
`seam-overlay/overlay-run.log`). This is evidence for the post-tag fix, not a gate record, and it does not change the GPU
gate's verdict.

### The CUDA image towers' real-checkpoint tests ran in no gate (a coverage gap, not a red)

GTW2 (`5fb463441`, 2026-11-27, after v0.25.0) moved the CUDA tower code and its tests into `backend/cuda/internal/towers`.
`cmd/gate gpu` lists only `./backend/cuda/` and `./backend/cuda/kernels/` in its cells, so none of its streams contains a
towers test. (Separately, the heavy tier ran 692 tests here against 1,893 at v0.25.0, its `small` group 101 against 620. The
move does not explain that: the towers package holds 47 tests, and `backend/cuda`'s own test functions went only from 775 to
748. It was not investigated further.) `gate quick -full` does run the package, but its `[checkpoint]` cell runs without
`GOINFER_HEAVY_TESTS`, so the real-tower tests skip there (2 pass, 11 skip): `TestSiglipCUDA_real`,
`TestSiglipCUDA_int8VsFloat32`, `TestSiglipCUDA_fusedAttentionKernelDefectsReal`, `TestQwen25CUDA_real`,
`TestGridVisionCUDA_real`, `TestGridVisionCUDA_deepstackReal`, `TestG4VCUDA_gemma4E2B`, and the two S17 profile tests. A skip is
not a pass. GTW1 (`6efa18c0a`) made the same move for Metal; whether the Metal gate has the same hole was not checked here.

**The tests, run by hand at the candidate (evidence, not a gate record).** `GOINFER_HEAVY_TESTS=1 go test -count=1 -tags 'cuda
goinfer_testhooks' -v ./backend/cuda/internal/towers/` in the same clean worktree, under the exclusive timing lock, 21:47 to 21:58
PST: **41 pass, 2 skip, 0 fail**. The two skips are the package's SKIP-MEASURE tests. Every real-tower test named above passes,
among them `TestSiglipCUDA_real`, `TestQwen25CUDA_real`, `TestGridVisionCUDA_real`, `TestGridVisionCUDA_deepstackReal` and
`TestG4VCUDA_gemma4E2B` (`candidate-7bc339c77/towers-heavy/`). The gate's package list needs the towers package; that fix is
for after the tag. Older and unchanged by GTW2: `TestAudioEncoder_realMatchesCPU` and `TestWhisperSmall_clipsOnDevice` build
only under `cuda && realckpt`, which no gate passes, at v0.25.0 as now.

### Before the runs: the hand-built `.giw` bundles were rebuilt at v18

`f59026353` (2026-11-26, the Mellum GGUF rope fix) moved the `.giw` format to v18, and this build reads only v18. The box's
hand-built bundles were still v17, so the first GPU-gate run (11:43 PST, stopped at 13:00 PST) failed every 26B and 35B
heavy test on load ("serialized weights: format v17, this build reads v18"). The parity
sweep's W4A8 pair and GLM-4.5-Air bundle would have failed the same way. That run was stopped and its log kept
(`candidate-7bc339c77/gate-gpu-cuda-run1-aborted.log`). Before it was stopped, the clean-GPU check, the seam, the kernel-level
suite and the resident parity gates had passed.

With the maintainer's approval, `cmd/prequant` built at `7bc339c77` rebuilt each bundle from the source and flags its v17
header names (streamed, int8 embedding, canonical layout). Each was written to a temporary name, compared with the v17 file,
and renamed over it: `GLM-4.5-Air-Q2_K.int4.giw`, `qwen3.6-35b-a3b-int4.giw`, `gemma4-26b-int4.giw`,
`qwen15-w4a8-int4.giw` and `qwen15-w4a8-int8.giw`. The one missing sidecar the heavy tier names,
`mellum2.1-thinking.int4.e4h.cuda.v18.giw`, was added. 13:03 to 13:32 PST; `candidate-7bc339c77/giw-v18/` has the script, the
log and the comparisons. What the comparison of each payload (everything after the header) found against its v17 file:

- **Both W4A8 halves:** identical but for the 4-byte weights CRC. So were a 0.5B v17/v18 sidecar pair already on disk.
- **`qwen3.6-35b-a3b-int4`:** identical for the first 1.02 GB, then 640 bytes longer (16 bytes for each of its 40 layers),
  consistent with a per-layer field the current writer adds. A layout difference, so it says nothing about the values.
- **`gemma4-26b-int4`** (and the new mellum sidecar against its v17 sibling): the same payload length, but different bytes from
  0.77 GB (0.27 GB) in. Both are built from safetensors directories. The cause is not characterized, and the 26B's v17 file
  no longer exists to compare against. The GPU gate's 26B tests pass on the new bundle.
- **`GLM-4.5-Air`:** not compared. The first version of the comparer was not alignment-aware (the config JSON is 112 bytes
  longer, so everything after it shifts), and the v17 file had already been replaced when that was noticed.
  `glm-air_GLM-4.5-Air-Q2_K.int4.giw.cmp.txt` is that first, uninformative output. The parity sweep's GLM gate passes on the
  new bundle.

## The rows at the earlier candidate `bfce89962`

| row | at | result | record | where |
|---|---|---|---|---|
| Metal GPU gate (`go run ./cmd/gate gpu`, the heavy tier on) | 06:21:40 to 06:28:26 PST | **PASS**: 10 pass, 2 skip, 0 fail | `docs/measurements/gpu-gate/metal-20261128T142826Z-bfce8996.json` | `gate-gpu-metal-bfce8996.log` |
| darwin deferred tests (`go run ./cmd/gate quick -full -base v0.25.0`) | 07:08:43 to 07:55:49 PST | **RED**: 4,197 pass, 666 skip, 1 fail; the fail is a test-helper bug | `docs/measurements/quick-full/darwin-arm64-20261128T155549Z-bfce8996.json` | `quick-full-darwin/README.md` |
| tool-call smoke (not a gate row) | 06:22 to 08:03 PST, three runs | named and `required` calls hold the new keywords; an unwrapped call under `auto` is not constrained, as on v0.25.0 | none | `tool-call-smoke/README.md` |

- **The Metal GPU gate's two skips** are its own: the clean-GPU check (no `nvidia-smi` on this host) and 31 CI hygiene steps
  that run only on Linux. A skip is not a pass; the Linux box's run covers the second.
- **An earlier Metal GPU-gate record at the same commit is a FAIL**
  (`docs/measurements/gpu-gate/metal-20261128T142048Z-bfce8996.json`, `gate-gpu-metal-bfce8996-run1.log`): the launcher's
  `python3` had no PyYAML, so the gate could not derive CI's check set and failed that one step (9 pass, 1 skip, 1 fail). No
  test failed. The launcher now puts the Python that has it first and checks before it starts
  (`run-relgate-gpu-mac.sh`); the run above is the re-run. The newest record at the same code decides.
- **The deferred-tests row is red until its one failing cell is fixed or accepted.** A fix changes test files under
  `backend/webgpu/` and `backend/cuda/`, which voids both records above; an acceptance is an entry in the release's accepted
  file, which only the maintainer adds. The fix is pull request #1462, open and not set to merge. The Linux CUDA
  box's rows are exposed to the same crash (`quick-full-darwin/README.md`, "It is not a matter of page size").

`qf-mac.sh` and `run-relgate-gpu-mac.sh` are the two launchers.
