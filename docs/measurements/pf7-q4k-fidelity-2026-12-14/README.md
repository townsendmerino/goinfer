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

Not yet run.
