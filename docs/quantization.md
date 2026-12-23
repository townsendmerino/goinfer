# Quantization: what goinfer stands behind, and why

**Status: policy, 2026-09-06.** This page states a stance. Every number in it is measured and
points at the record that measured it; where there is no evidence, it says so rather than
extrapolating.

---

## The short version

| | |
|---|---|
| **Recommended, gated, default** | `int4` (W4A8) for dense models · `int8int8` (W8A8) where accuracy matters more than RAM |
| **Phi-3 and Phi-4, by default** | `q4k` for a `.gguf` on the CPU, CUDA and Metal: the file's Q4_K blocks exact, the rest int8, with per-32 activations on the CPU and CUDA and none quantized on Metal, since per-vector int8 activations break these families (int8int8 with per-32 scales for any other source, and on WebGPU) |
| **Supported with a caveat** | `int4mix` (attention int8, FFN int4) · `f32` (the reference, and the slowest thing here) |
| **Read but not endorsed** | 15 ggml types, including Q2_K and Q3_K |
| **Measured and refused** | 3-bit KV cache · resident int8 for Mamba-2 hybrids · weight-space per-row IMMA scale search |

## Reading a format is not standing behind it

This is the distinction that makes goinfer's answer different from a runtime that computes in the
format it loads.

goinfer **reads** 15 ggml types — `F32`, `F16`, `Q4_0`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`,
`Q2_K`, `Q3_K`, `IQ2_S`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4` — and then **requantizes** to one of
five resident precisions it actually computes in: `f32`, `int8`, `int8int8`, `int4`, `int4mix`.
The on-disk type is a transport question; the resident precision is what the arithmetic runs at.
`q4k` is the exception: it computes on the file's own Q4_K blocks, and on its Q5_K and Q6_K ones where the machine has a
kernel for them. A CPU load straight from the file (`--direct-load`) also keeps Q8_0 projections, mapped in place: closer to
the file than int8, and a little slower to decode.

So the honest floor is set by **whichever of the two is lossier**, and reading a Q2_K file at
`--quant int8int8` does not buy you int8 quality — it buys you Q2_K quality computed carefully.
The reverse is also true and less obvious: a pristine f32 checkpoint run at `int4` is bounded by
int4, not by the source.

**We deliberately do not refuse low-bit sources**, and copying a "no Q1–Q3" rule would contradict
our own practice: goinfer's real-model gates for GLM-4.5-Air (106B-A12B) and Llama-4-Scout
(109B) both start from **Q2_K** checkpoints, because that is the only form in which those models
fit the hardware they were validated on. Refusing to read them would not have raised anyone's
quality; it would have removed two families from the gated set. What we do instead is decline to
*recommend* them, and say what is and is not known about them — below.

## What we recommend, and the measurement behind it

### `int4` (W4A8) — the default

int4 weights with int8 activations. It is the default because it was measured to be the best
accuracy-per-byte on the shapes this project targets, not because it is smallest.

- **Nemotron-H, int4-resident vs f32:** 92.5% greedy agreement, ppl 1.677 against f32's 1.695,
  KL 0.058 — and, decisively, **top-2 agreement 99.6%**, with 16 of 17 disagreements picking f32's
  own #2 and **zero** harmful. That is what flipped it default-on
  ([`nemotron-resident.md`](completed/nemotron-resident.md)).
- **Coherence at scale:** Llama-4-Scout 109B from a Q2_K source at int4 generates coherent,
  factual text; gemma4-26b at int4 is fully coherent once its real chat template is rendered.

> **A trap worth naming, because it cost real time:** an apparent int4 "quality deficit" on
> gemma4-26b was entirely an evaluation artifact — raw completion prompts on an instruction-tuned
> model are off-distribution. Render the model's chat template before judging quantization
> coherence, and do not read greedy repetition as a broken quantizer.

### `int8int8` (W8A8) — when accuracy matters more than RAM

int8 weights and int8 activations on native SDOT/VNNI on CUDA and the CPU backend, and native W8A8
GEMV on Metal (`backend/metal/kernels/decode_gemv_w8a8.metal`) for dense models and generic resident
MoE models whose body projections are int8-kind with `K` a multiple of 4 (`backend/metal/weights.go:w8Eligible`).
Metal also runs `int4mix` natively (attention W8A8, FFN int4) on plain pre-norm dense models
(`backend/metal/weights.go:w8AttnEligible`). Models outside those lanes on Metal (recurrent
Mamba/DeltaNet hybrids, Gemma-4 MoE, paged or gpt-oss MoE, and K=V layers) re-quantize int8 weights
to W4A8 (int4) at resident build time, which `decoder.Model.DecodePath()` reports as
`metal-resident (int8int8→int4, no Metal int8 GEMV kernel)`.

> **On `--backend cpu`, arm64 now keeps a single `int4` copy (~0.56 bytes/element).** An earlier
> arm64 layout kept canonical nibbles beside the W4A8 row4 repack (**1.2500 bytes/element** against
> `int8int8`'s **1.0156**, [`task-first-hour.md`](completed/task-first-hour.md)). Today a `--backend cpu`
> load holds only the kernel's own layout (~0.56 bytes/element, smaller and faster than `int8int8`),
> while a non-CPU backend load on an arm64 host that retains canonical nibbles for CPU fallback holds
> ~1.1 bytes/element; the fit guard prices whichever the load keeps (`decoder/fitguard.go:quantBytesPerElemFor`).

### `int4mix` — attention int8, FFN int4

A load-time policy, not a resident precision: attention (plus embed/head/router) stays int8 where
a calibration spike found the int4 loss concentrated, and the FFN bulk goes int4. GGUF load path
only. Near-int8 quality at below-int8 RAM.

### `bf16` and `f16`: the exact mode, at half f32's memory (CPU, safetensors only)

`--quant bf16` (`f16` for an IEEE-half checkpoint) holds each matmul weight as 16-bit bit patterns and widens 32 rows at a time into
the f32 kernel. Over a bf16 checkpoint the forward is the f32 forward bit for bit (`decoder/half16_test.go`), so it is the choice when
a lossy quant would change the answer and f32 would not fit: `qwen2.5-0.5b-instruct` serves from 1.6 GB resident against f32's 4.3 GB,
with a byte-equal greedy reply. On an M1 Pro it decodes 2.82 times faster than f32 (36.4 against 12.9 tok/s, by day, exploratory: [bf16-neon-widen-2026-10-11.md](measurements/bf16-neon-widen-2026-10-11.md)); its speed against int4 is not measured. A GPU backend, a `.gguf` and a `.giw`
refuse it by name, and it builds no sidecar. A source that is not already 16-bit is rounded to it, and then it is not f32's answer.

### `--native-dense`: a GGUF's 1.6 to 4.5-bit blocks as stored (CPU, Metal and CUDA)

Attention and MLP tensors that a GGUF stores as `Q2_0`, `MXFP4`, `NVFP4`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`,
`IQ3_S`, `IQ4_NL` or `IQ4_XS` are re-quantized to
`--quant` by default. `--native-dense` (`Options.NativeDense`) keeps them as the file's own blocks, mapped in place, and every other
tensor still loads at `--quant`. The second rounding goes away and the weights take the file's size. CPU, Metal and CUDA all run all twelve
kinds (including NVFP4 scalar `.scale` companions), with Metal executing them on its f32-activation `q4k` lane via zero-copy `MAP_SHARED`
aliasing and CUDA executing them through `native_moe.ptx`'s f32-activation dense GEMVs. WebGPU refuses `--native-dense` at load. On CPU the kernels decode blocks into f32 and are slower than int8 and int4,
so `--native-dense` is an opt-in for when memory or the file's exact weights matter more than speed. No quality or speed figure has been
measured on a real checkpoint in these formats.

## What we refuse, and why — each one measured, not assumed

A stance is only worth stating if something is actually excluded. These were funded, measured, and
closed:

- **3-bit KV cache (TurboQuant).** Spiked and killed: **22–30× worse than int8 KV**, even with a
  foldable Hadamard. int8 KV shipped; int4 KV is deferred behind it because int8 was sufficient.
  The NO-GO still stands as of the 2026-09-02 audit (L-10).
- **Resident int8 for Mamba-2 hybrids.** Granite's resident int8 decode sat at **66% agreement**
  with f32 and the gap proved **precision-invariant** — W8A8 66% ≈ f16 64% ≈ W8A16 — so it is not
  a precision knob but distributed accumulation over a 40-layer MoE stack. Closed, opt-in,
  greedy-only, and explicitly *do not re-fund* ([`nemotron-resident.md`](completed/nemotron-resident.md)).
- **Weight-space per-row IMMA scale search.** A 1.24× win in weight space; the forward gate put it
  at **ppl 108 against 28.5**. The cheap path died there, and the lesson stuck: a weight-space
  proxy can look fine while the forward is destroyed.

## Why MoE changes the answer

The single most useful thing this project has measured about low-bit inference is that **routers
have a cliff dense models do not.**

A **bit-identical** router still flips its top-k selection in **779 of 3200 (step, layer) pairs**
under ~0.5% input noise — routing flips are pervasive, not rare near-ties. So on a MoE, a small
weight perturbation is not a small output perturbation: it can select a different expert entirely,
which is discrete.

Nemotron-H is the control that confirms the mechanism: it has no MoE router, and its int4
perturbations stayed **smooth** — 92.5% agreement with benign disagreements — where granite's
MoE stack hit a wall. That is why `int4` is the confident default on dense and why low-bit MoE
carries a caveat rather than a blanket blessing.

**Practical consequence:** treat a quantization result on a dense model as saying nothing about a
MoE of the same size, and floor the *mean* rather than the min-over-N when judging router
stability.

## What we do not know

Stated so nobody reads absence as endorsement:

- **No perplexity or agreement numbers for the Q2_K/Q3_K/IQ2_S/IQ3_S read paths.** They are gated
  for *correct unpacking* — the bytes become the numbers the reference library says they should —
  and for end-to-end coherence on the two real checkpoints named above. Nobody has measured what
  those sources cost in quality against their own f16 originals, and this page will not guess.
- **`--embed-int4`** is disclosed as lossy at roughly **2.3 points of top-1**, mostly on rare
  tokens (measured before 2026-09-28). **Re-measured 2026-11-20 against HF f32 on real long prompts, on CUDA and the CPU** (`measurements/embed-int4-longctx-2026-11-20/README.md`, #1160): against the int8 head, 1.0 pt of top-1 on the 0.5B coder and 2.1 on the 1.5B, pooled over 256 to 8192 tokens. It is 0.8 pts at 256 tokens and 2–4 pts at some longer K, with about 1.2× the KL. The 1.5B misses that check's registered non-inferiority bar. It is **default ON**
  since 2026-09-28 (owner decision: the CPU decode-gap work made the LM head a bigger share of a
  token — `docs/measurements/cpu-decode-peer-gap-2026-09-27.md` — and the quality re-eval was
  explicitly parked, not re-run, before the flip); pass `--embed-int4=false` for the int8 pin
  instead. **Since 2026-10-09 it reaches every safetensors loader**: before, gpt2, granite, nemotron_h, phi3, glm_ocr, spark2_5, llama4_text, gpt_oss and internlm2 built their head at int8 whatever the flag said (found by option D's `HeadTable()` assertion), so on those families a default load now holds an int4 head. A sidecar built before the change keeps its int8 head until rebuilt; serve's banner line `head table:` reports which. It works with the sidecar `.giw` cache (baked into its own `e4h`-suffixed cache key,
  distinct from a plain-head sidecar of the same source and quant — `internal/runtime/prequant.go`'s
  `streamCachePath`) as well as a direct load.
  - **On Metal the default is off (since 2026-09-30),** whether `--backend metal` is named or chosen by
    `--backend auto`. The Metal resident runner does not accept an int4 embedding table
    (`weight kind "int4" is not int8`). From 2026-09-28 to 2026-09-30 the default was on there
    too, so a plain Metal load declined the resident and decoded on the CPU (`decode path: cpu (int4) — requested
    metal → running on cpu`). An explicit `--embed-int4` on Metal is still honoured, and then runs on the CPU.
  - Checked 2026-09-30 on the 0.5B coder: with the int4 table, CUDA stays `cuda-resident (int4)` (nobara-pc) and
    WebGPU stays `webgpu:metal-resident (int4)` (M1 Pro), so the default stays on for them. Only Metal declined.
  - The flip's quality and speed were measured on the CPU backend only.
  - **From 1B parameters up the default is the int8 head (since 2026-11-20, owner decision).** On a long-context
    agreement gate the int4 head passed on the 0.5B and failed on the 1.5B (agreement −2.08 points, lower confidence
    bound −3.21; the record is goinfer issue #1160's accuracy check of 2026-11-20, filed under `docs/measurements/` by its own PR). The load counts the model's parameters
    from its tensor directory before it picks the sidecar (`decoder.EmbedInt4For`, `PeekParamCount`), so the rule is
    about size, not family; a size it cannot read (a prebuilt `.giw`) keeps the int4 default. An explicit
    `--embed-int4` or `--embed-int4=false`, or serve's per-model `embed-int4=` key, wins at any size. A load of a 1B+
    `.gguf` now opens the plain-head sidecar, which it builds once if only the `e4h` one exists.
  - **On CUDA, Qwen3-ASR's default is the int8 head too,** though it is under 1B parameters. On 73
    LibriSpeech clips with its encoder on the GPU, the CUDA decoder made 63 word errors of 1,150 with the int4 head and 51 with the int8
    one, against the CPU decoder's 54 with either, for 66 MiB more GPU memory (`docs/measurements/is-p49-audio-resident-2026-12/RESULTS.md`). Every other backend keeps the size rule,
    and the other families under 1B parameters have not been measured this way.
- The recommendation is for the families and shapes in `parity_manifest.json`. A family outside
  the gated set inherits no promise from this page.

## Sources

[`nemotron-resident.md`](completed/nemotron-resident.md) (int4 default-on evidence; the granite contrast) ·
[`task-first-hour.md`](completed/task-first-hour.md) (the arm64 int4/int8 footprint inversion) ·
[`audit-2026-09-02.md`](completed/audit-2026-09-02.md) L-10 (the 3-bit KV NO-GO) ·
[`release-1.0-gate.md`](release-1.0-gate.md) (router flips, 779 of 3200) ·
[`benchmarks.md`](benchmarks.md) (speed rows and their provenance) ·
`internal/app/serveapp/main.go` (`-quant`, the flag this page explains)
