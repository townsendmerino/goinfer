# PF7 q4k fast prefill: fidelity on hd=128 Qwen models (registration, 2026-12-14)

Registered 2026-12-14 at 11:17 PST, before any cell had run. Amended at 11:33 PST, still before any cell, to test the final head of PR #1758 (c5d1ca2de, merged into this branch) and to add the coordinator's full device-test list. Rows: PF7, PF5b. Item: PF7-fidelity.

**Question.** With the q4k fast prefill opted in (`GOINFER_CUDA_FAST_PREFILL=q4k`: `gemm_g32_mma` and fp16 `attn_fused`), does
the last-row prefill output of two hd=128 Qwen models stay within the fidelity bar that the Phi-3-mini q4k test applies? The only
evidence so far is Phi-3-mini (hd=96).

**Instrument.** `TestQ4KFastPrefill_modelFidelity` (backend/cuda, `-tags 'cuda goinfer_testhooks'`, branch `pf7-fidelity-qwen`
off PR #1758's head). It runs the same rig and bar as `TestQ4KFastPrefill_phi3FidelityAndSpeed`, generalized to take a model path.
Arms per prompt: exact (both levers off), exact again (the do-nothing arm), and fast (both levers on). Each arm prefills K
tokens through `PrefillLast` and then greedy-decodes 32 tokens. The fast arm must launch both levers, or the test fails.

**Prompts.** The prefill gate's set A, first five files (audit-2026-09-02, QUEUE, queue-engineering, ollama-chase,
benchmarks), each encoded and repeated to K tokens. All five run at every depth.

**Models** (fast local disk, `~/models`, never the archive), each loaded at `Quant: "q4k"` with the default resident plan:

| model | file | sha256 prefix |
|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct Q4_K_M | `~/models/qwen15/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `cc324af070c2ecbf` |
| Qwen2.5-7B-Instruct Q4_K_M | `~/models/qwen2.5-7b-instruct-q4_k_m.gguf` | `65b8fcd92af6b4fe` |
| Phi-3-mini-4k-instruct q4 (control, hd=96) | `~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf` | `8a83c7fb9049a9b2` |

**Depths.** K = 512, 1024, and max. Max is the resident context of the default load (logged as `PLAN … resident context`) less the
32 decode steps. If a model's load is refused, that refusal is the result for that model; the fit guard is not bypassed and the
model is not shrunk.

**Bar** (the Phi-3 test's, unchanged). A cell PASSES when, on every one of its prompts, the fast arm's last-row logits are finite,
their cosine with the exact arm's is at least 0.999, and its argmax equals the exact arm's. Decode agreement (tokens equal out of
32) and max|diff| are reported, not asserted. The test defines no ambiguous band, so none is registered: a cell passes or fails.

**Do-nothing arm.** Exact against exact, on every prompt. The exact path is expected to be deterministic (cosine 1, 32/32 decode).
If it is not (cosine below 0.999 or a different argmax), that model's fast-arm cells are VOID, because the instrument cannot tell
the lever from run-to-run noise. They are not graded.

**Lever split** (runs inside the test). For a failing cell, each prompt is re-run with attention alone and with the GEMM alone
against the same exact arm. The record says which lever carries the miss. No kernel is changed in this task.

**Outcomes.**
- PASS: every cell of both Qwen models passes. q4k fast prefill meets the Phi-3 bar on hd=128 Qwen.
- FAIL: any Qwen cell fails. Fast prefill stays opt-in only, and the record names the cell, its numbers and the lever.
- The Phi-3 control is graded by the same bar and reported beside the Qwen results. A Phi-3 failure is a finding about the bar's
  depth coverage (the PR's own test runs 512 and 3900 only), not a Qwen verdict.

**Stopping rule.** One run per model, all cells to completion, no early stop and no re-runs to "confirm". A model run is void and
re-run once if, at its start, the 1-minute load average is above 8.0 or `MemAvailable` is below the load's need plus 2 GB.

**Run conditions.** RTX 2070 SUPER, 8 GB, driver 620.70.06. The whole sequence holds the exclusive timing lock (`repotool
timing-lock run --label pf7-fidelity`). The run vets and builds one test binary inside the lock and executed from `backend/cuda` with `-test.v`
and an explicit timeout. The desktop compositor's CUDA context (`kwin_wayland`, 157 MiB at registration) is noted.

**Also owed, same lock, after the cells.** The PR #1758 device tests: `TestGemmG32MMA_*`, `TestChoosePassKernels_g32OptIn`,
`TestFastPrefillQ4K_optionReachesThePass`, `TestFusedAttnNote_namesOnlyLoadedG32Gemm`, `TestGemmMMA_selector`,
`TestFastPrefillFloor_selector`; the CUDA memory and admission censuses (`TestBackendMemoryCensus_cuda`,
`TestBackendAdmissionCensus_cuda`: #1758 restored the census blob from before #1756, which is right only if the device
agrees); `TestMoERows_gemma4RouterEqualsPerRow` and `TestAttnFused_vsExact`; and on Phi-3,
`TestQ4KFastPrefill_phi3FidelityAndSpeed`, `TestFastPrefillQ4K_phi3LoadOptIn` and `TestQ4K_phi3ResidentMatchesCPU`. The PF5b (#1754) tests:
`TestMoEExpertMajorGemma4CUDA_bitIdentical` and `TestMoEExpertMajorCUDA_residualIdentical`, with the generated gemma4-moe-tiny
fixtures present. A SKIP counts as not run.

## Amendment, 12:14 PST, before any Qwen cell ran

This amendment was decided on cost alone. The fit check gave both Qwen models a 16384-position resident context, so their
max cell is K=16352. Phi-3's exact prefill took 1.33 s at K=512, 3.85 s at 1024 and 39.5 s at 4064, growing as about
K^1.7. Extrapolated, one Qwen 7B exact prefill at 16352 takes roughly 400–630 s. The registered max cell runs 10 exact
prefills (5 prompts, exact plus do-nothing), which is 1.1–1.75 h for that cell alone: past the test's 60-minute timeout and
the 2-hour run limit. No Qwen fidelity number had been produced. Phi-3's 512 and 1024 cells had passed; Phi-3's cells keep
the registered design.

- For both Qwen models, the max cell (K=16352) runs prompts 0 and 1 (2 prompts, as the Phi-3 test does at its deepest
  depth). The do-nothing arm runs on prompt 0 only. The 512 and 1024 cells are unchanged: 5 prompts, do-nothing arm on each.
- The bar, the void rule for the do-nothing arm, the lever split and the outcomes are unchanged.
- Mechanics: the first run's loop was already parsed, so its two Qwen test processes were stopped as they started, before
  any cell output, and its device tests ran next. The Qwen cells run in a second locked run (`run-qwen.sh`, depth spec
  `512,1024,max:2:1`, 90-minute timeout per model). The stopped processes' logs are kept as `fidelity-qwen*.stopped.log`.
- Expected wall time for the Qwen run: about 45–60 min.

## Addendum, 12:39 PST: the registered max cell runs as first registered

The amendment's cost estimate was wrong. Measured exact prefill at K=16352 took 28 s on Qwen 1.5B (projected 180–280 s)
and 194 s on Qwen 7B (projected 400–630 s), because Qwen's grouped-query attention costs far less than Phi-3's full
multi-head attention. The registered design (5 prompts, do-nothing arm on each) therefore fits in about 50 minutes, so it
runs as a third locked run (`run-qwen-max.sh`, depth spec `max`). This was decided after the amended 2-prompt max cells had
passed. Adding prompts can only add failures, so the verdict at the max depth is the 5-prompt cell. The 2-prompt cell is
reported beside it.

## Results

**Verdict: PASS.** Every requested device test also passes (below). Every registered cell of both Qwen models passes the bar, and so does every cell of the Phi-3 control.
The do-nothing arm was bit-identical (cosine 1, max|diff| 0, 32/32 decode) on all 45 prompts where it ran, so no cell is
void. The lever split never triggered.

| model | K | prompts | min cosine (bar 0.999) | argmax | decode agreement (reported) | do-nothing arm | verdict |
|---|---|---|---|---|---|---|---|
| Phi-3-mini q4 (control, hd=96) | 512 | 5 | 0.99975439 | 5/5 | 101/160 | 5/5 identical | PASS |
| | 1024 | 5 | 0.99992782 | 5/5 | 151/160 | 5/5 identical | PASS |
| | 4064 | 5 | 0.99979864 | 5/5 | 154/160 | 5/5 identical | PASS |
| Qwen2.5-Coder-1.5B Q4_K_M | 512 | 5 | 0.99975869 | 5/5 | 125/160 | 5/5 identical | PASS |
| | 1024 | 5 | 0.99974217 | 5/5 | 129/160 | 5/5 identical | PASS |
| | 16352 (registered) | 5 | 0.99984503 | 5/5 | 120/160 | 5/5 identical | PASS |
| | 16352 (amended) | 2 | 0.99984503 | 2/2 | 37/64 | 1/1 identical | PASS |
| Qwen2.5-7B Q4_K_M | 512 | 5 | 0.99932213 | 5/5 | 160/160 | 5/5 identical | PASS |
| | 1024 | 5 | 0.99936077 | 5/5 | 160/160 | 5/5 identical | PASS |
| | 16352 (registered) | 5 | 0.99977882 | 5/5 | 123/160 | 5/5 identical | PASS |
| | 16352 (amended) | 2 | 0.99977882 | 2/2 | 37/64 | 1/1 identical | PASS |

- The closest cell to the bar is Qwen 7B at K=512 (prompt 3, cosine 0.99932). It is 0.0003 above the bar, and its 32-token
  continuations match the exact arm on all five prompts.
- The registered and amended max cells agree exactly on their shared prompts 0 and 1. The fast path is therefore
  deterministic as well as the exact one.
- Decode agreement is reported only. A divergence starts at a token where the two arms' top-2 logits are close, and both
  arms then continue greedily from different text. Phi-3 at K=512 reproduces the 101 of 160 that #1756 reported.
- Every fast arm launched both levers (q4k fast attention and `gemm_g32_mma`). The exact arms launched neither.
- Exact prefill at K=16352 took 28.3 s on Qwen 1.5B and 194 s on Qwen 7B. Phi-3's exact prefill took 1.33 s at 512, 3.85 s at
  1024 and 39.5 s at 4064. These are fidelity runs, and the times are context only.

**What this answers, and what it does not.** At q4k, with fast prefill opted in, the last-row output stays within the Phi-3
bar on two hd=128 grouped-query Qwen models up to their 16k resident context. It is evidence about the bar as written:
last-row cosine and argmax on five prose prompts. It is not evidence that generations are unchanged. Long continuations do
diverge, as they do on Phi-3. It also does not decide whether q4k fast prefill should be on by default. That decision is the
maintainer's, and this record changes nothing about it.

### Device tests (PR #1758 final head c5d1ca2de, and PF5b)

Logs: `device-tests.log.gz` (run 1), `device-attnfused.log` (run 2), `device-g32-kernels.log` (after run 3).

- PF7 selectors (run 1, `./backend/cuda/`): `--- PASS` for `TestGemmMMA_selectorKeepsExactBelowFloor`,
  `TestFastPrefillFloor_selectorHonoursIt`, `TestGemmG32MMA_selector` (its nine subtests), `TestChoosePassKernels_g32OptIn`
  (13 knob/actG32 subtests), `TestFastPrefillQ4K_optionReachesThePass` (6 subtests) and
  `TestFusedAttnNote_namesOnlyLoadedG32Gemm`.
- The other two `TestGemmG32MMA_*` tests live outside `./backend/cuda/`, so the requested command line never reached them:
  `TestGemmG32MMA_vsExact` (`backend/cuda/kernels`, the kernel's device test) and `TestGemmG32MMA_matchesCuDefines`
  (`backend/cuda/internal/launchgeom`). They ran afterwards under the lock (`run-g32-kernels.sh`, `device-g32-kernels.log`):
  `--- PASS: TestGemmG32MMA_vsExact (0.38s)`, with nine subtests (Q4_K, Q5_K and Q6_K at N64/K256/M16, N130/K512/M65 and
  N192/K1024/M129), and `--- PASS: TestGemmG32MMA_matchesCuDefines (0.00s)`. Both ran 13:27:52–13:27:54 PST at
  c5fd5deb6, with a 1-minute load of 1.13.
- Censuses: `--- PASS: TestBackendMemoryCensus_cuda (6.17s)` and its three plants. The device agrees with the census blob
  that #1758 restored. `TestBackendAdmissionCensus_cuda` also passes.
- `--- PASS: TestMoERows_gemma4RouterEqualsPerRow (0.37s)`.
- `TestAttnFused_vsExact`: in run 1 it printed `--- SKIP` (`SKIP-HEAVY`), because #1758's command line does not set
  `GOINFER_HEAVY_TESTS=1`. Re-run in run 2 with that set and `GOINFER_CUDA_MODEL` naming Qwen 1.5B:
  `--- PASS: TestAttnFused_vsExact (5.07s)`, 226 subtests passed, none skipped.
- Phi-3 (`GOINFER_HEAVY_TESTS=1`): `--- PASS: TestQ4K_phi3ResidentMatchesCPU (103.53s)`,
  `--- PASS: TestQ4KFastPrefill_phi3FidelityAndSpeed (231.60s)` and `--- PASS: TestFastPrefillQ4K_phi3LoadOptIn (5.84s)`.
  The fidelity part gave K=512 minCos 0.99975439, argmax 5/5, decode 101/160; K=3900 minCos 0.99986156, argmax 2/2,
  decode 59/64. The speed part gave A B B A K=512 (10 pairs) median 6.80x, 10/10 pairs faster (asserted); K=3900 (2 pairs)
  median 17.03x (reported).
- PF5b (#1754): `--- PASS: TestMoEExpertMajorGemma4CUDA_bitIdentical (1.62s)` and
  `--- PASS: TestMoEExpertMajorCUDA_residualIdentical (3.88s)`. All six fixture subtests ran. The two generated gemma4-moe-tiny
  fixtures were copied into the worktree, gitignored and not committed.

### Provenance

- **Hardware and driver:** RTX 2070 SUPER, 8 GB, NVIDIA driver 620.70.06, 16-core host.
- **Code:** branch `pf7-fidelity-qwen`. Run 1 at fae701b89 and run 2 at 0eaaa61a7, both carrying PR #1758's final head
  c5d1ca2de merged in. Run 3 at c5fd5deb6. The test code is identical across all three runs; only scripts and this record
  changed between them.
- **Models:** paths and sha256 prefixes in the registration table, all on local NVMe under `~/models`.
- **Date:** 2026-12-14. Run 1 held the exclusive timing lock 12:09:56–12:24:32 PST, run 2 12:24:36–12:38:21, and run 3
  12:38:40–13:17:50.
- **Load at each model's start:** 1-minute load 0.88–3.68 (void threshold 8.0), and `MemAvailable` about 60 GB on every
  start, so no void.
- **GPU state:** temperature 54–71 °C at the starts, 844 MiB in use before each load. The desktop compositor `kwin_wayland`
  held 157 MiB throughout.
- **Lock overlaps:** none inside the runs. One build of this branch ran unlocked from 11:13:30 to 11:15:05 PST, during
  another run's untimed model load and warm pass. That run's record notes it.

### What happened during the runs

- The Qwen processes of run 1 were stopped by PID at 12:18:19, before any cell output (`fidelity-qwen*.stopped.log`), as
  the amendment describes.
- An earlier launch at 12:02 built and exited without running anything. Its script used `exit` inside a `{ }` group. It was
  fixed in fae701b89.
