# WebGPU against goinfer's own CUDA and Metal, re-measured (registered 2026-12-23, before any timed run)

**Question.** What share of goinfer's own CUDA and Metal speed does its WebGPU backend reach now? `docs/benchmarks.md` §B8.1
answers for goinfer `018cbe74c` (2026-11-20/23). WebGPU's decode attention, int4 prefill and shader compilation have changed
since, and so have CUDA and Metal; each WebGPU change was timed only against WebGPU's own older form. The figures here replace
§B8.1's, so this is a published number and takes the full discipline.

**Design: the November one, with new servers.** Cells, harness, prompts, flags, grader and void rule are those of
[`../webgpu-baseline-2026-11/registration.md`](../webgpu-baseline-2026-11/registration.md). The harness runs from a clean tree at
`018cbe74c`, the commit November used, so only the two server binaries differ.

| | RTX 2070 SUPER, 8 GB (WebGPU over Vulkan against CUDA) | M1 Pro, 16 GB (WebGPU over Metal against Metal) |
|---|---|---|
| models, Q4_K_M GGUF, `-quant int4`, ctx 4096 | qwen2.5-coder 0.5B and 1.5B, qwen2.5-7b-instruct | qwen2.5-coder 0.5B and 1.5B |
| decode | depths 128 and 2048, 8 completions × 64 tokens × 2 runs a cell | the same |
| first token | the 1,024-token filler (1,052 tokens by `usage` in November), median of 6 unique-prefix requests a cell | the same |
| pairs | A B B A twice: 4 pairs a cell | the same |
| untimed | the longest context each server plans, from its banner | the same |

- **Build:** both servers of a machine from goinfer `0ee39f022`, aikit v2.4.0. Greedy, seed 1.
- **Metric:** WebGPU's share of the native speed per pair (decode: WebGPU ÷ native tok/s; first token: native ÷ WebGPU ms).
  Median of the 4 pairs, with min–max.
- **Valid cell:** 4 complete pairs, each arm on its resident decode path, token gate ok, no void start, no swap growth. Void: a cell
  that starts above load 8.0 (RTX box) or 4.0 (M1 Pro) or without its fit need in free memory. A void cell re-runs in place and is
  listed; three in a row stop the step.
- **Stopping rule:** fixed N, no early stop, no extra pairs. No pass or fail on a share, and no default rides on it.
- **Reading it beside November's:** two dated readings. No ratio is taken between the two sessions (`../noise-registry.md`, TE3).
- **Changed from November's run script:** on the M1 Pro a decode step waits up to 5 minutes, not 10, for load 2.0 and then starts;
  the void rule still decides each cell. The driver and OS versions are recorded, not pinned to November's.
- **Runner:** [`run.sh`](run.sh), under each machine's exclusive timing lock. **Cost:** about 35 minutes on the RTX 2070 SUPER and 45 on
  the M1 Pro in November; the two run at the same time.

## Prediction (written before any run)

From the in-process gains on the 1.5B (`changelog.d/`, 2026-12-22/23) laid over November's shares, with wide bands because the native
backends changed too:

| cell | 0.5B on CUDA's box | 1.5B | 7B | 0.5B on the M1 Pro | 1.5B |
|---|---|---|---|---|---|
| decode @128 | 0.50–0.70 | 0.55–0.75 | 0.70–0.90 | 0.28–0.40 | 0.35–0.48 |
| decode @2048 | 0.35–0.60 | 0.45–0.75 | 0.60–0.85 | 0.25–0.45 | 0.30–0.48 |
| first token | 0.15–0.35 | 0.20–0.38 | 0.25–0.50 | 0.12–0.28 | 0.15–0.30 |

## Amendment, 2026-12-23 10:14 PST, before the 1.5B @2048 step is repeated on the M1 Pro

- **What happened:** that step stopped after 3 of its 4 pairs. The harness waited its full 10 minutes for the machine to fall under 10%
  busy, then refused to go on. Its first three pairs had been read (0.326, 0.325, 0.312). The whole step is repeated; the stopped
  attempt is kept in `results-metal/attempt-1/` and is not pooled with it.
- **Token rule:** WebGPU's completions in this cell end after 63 of 64 tokens, every time. The harness calls such a cell *short*, which it
  defines as graded with the counts reported beside it, and voids a cell only when a completion falls under 32 tokens. November's
  grader accepted only *ok*, a case that never arose then. A short cell is graded here, with its token count stated: the rate is per
  token, so one token fewer does not favour either arm. [`grade_short.py`](grade_short.py) does this with November's grader unchanged.

## Amendment, 2026-12-23, evening: the first-token cells again, on newer servers, before any reading of them

Three changes to WebGPU's int4 prefill merged after the runs above (goinfer #2092, #2094 and #2095), so the first-token rows no longer
describe it. Decode is not repeated: none of the three touches it, and an unchanged arm is not measured twice.

- **Cells:** first token only, the same five, with the same harness, prompts, flags, A B B A order, 4 pairs, grader and void rule.
- **Servers:** goinfer `7fa33e467`, aikit v2.4.0. Both arms are rebuilt and re-timed, because Metal's own prefill changed too.
- **Runner:** `REV=7fa33e467 STEPS=ttft run.sh cuda|metal`, under each machine's exclusive timing lock. About 7 minutes on the RTX 2070 SUPER
  and 16 on the M1 Pro. Results go to `results-cuda-prefill/` and `results-metal-prefill/`.
- **Stopping rule and outcome:** fixed N, no extra pairs. Valid cells replace the first-token rows of §B8.1, whose decode rows keep this
  morning's date and commit. No ratio is taken between the two sessions.

**Prediction,** from the in-process gains of the two changes multiplied and laid over this morning's shares:

| | 0.5B, RTX card | 1.5B | 7B | 0.5B, M1 Pro | 1.5B |
|---|---|---|---|---|---|
| first token | 0.30–0.42 | 0.26–0.36 | 0.28–0.38 | 0.27–0.40 | 0.32–0.45 |
