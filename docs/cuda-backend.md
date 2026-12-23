# GPU (CUDA, cgo-free)

An additive, opt-in NVIDIA GPU backend that decodes **dense** models GPU-resident with
**no CUDA toolkit, no Python, no cgo** — it dlopens your existing NVIDIA driver and
JIT-compiles embedded PTX at runtime (`cuModuleLoadDataEx`). The default build stays
pure-Go CPU/WebGPU; CUDA is never the default.

## Build & run

```sh
# build the cuda submodule entrypoint (since v0.10.0 the root cmd/serve builds no backend —
# a -tags cuda on it fails the build; see the README build section)
CGO_ENABLED=0 go build -tags cuda -o goinfer-cuda github.com/townsendmerino/goinfer/backend/cuda/cmd/serve   # or …/backend/cuda/cmd/chat

# select it at runtime
./goinfer-cuda --backend cuda --model qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
```

`CGO_ENABLED=0` is honored throughout — the binary links only libc/libdl/libpthread; the
driver (`libcuda.so.1`) is dlopen'd at runtime. Verify with `ldd` (no `libnvrtc`, no
`libcudart`, no toolkit libs).

## Requirements

- An **NVIDIA GPU + driver** (already present if you have the card). **No CUDA toolkit.**
- Linux, x86-64. The backend also compiles for `windows/amd64` (below), where it has not been run.
- A **dense** checkpoint quantized to **int4/int8** (e.g. a q4_k_m GGUF). Qwen2 / Llama
  family.

### Windows

`GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -tags cuda ./cmd/serve ./cmd/chat`, run in `backend/cuda`, builds both
binaries, and CI checks that they keep compiling. They load `nvcuda.dll`, which the NVIDIA driver installs in
`System32`. **No one has run them on a Windows machine with an NVIDIA GPU yet**, so nothing in this document is claimed
for Windows, and the released Windows binaries are still the CPU ones. `-moe-experts-unpinned` is refused there when it
needs its packed-experts file, which is a Linux file mapping.

## Scope (dense residency only)

The resident GPU decode path covers **dense Qwen2/Llama** decode (the `DecodeRunnerEligible`
archs) plus **routed sparse MoE** (Mixtral-class), mixed int4/int8/f32 weights as the
checkpoint stores them. It is **decode-only** by design.

Which features it implements is not prose — it is
`decoder.ResidentBackendFeatures["cuda"]`, and admission is a subset check against the
features each arch derives from its own flags. A backend that has not shipped a kernel
declines rather than dropping the feature silently (`decoder/features.go`).

### Resident context capacity (`-ctx`)

The resident K/V caches are allocated once at load, so their capacity is fixed for the process. It
is raised with `-ctx N` (or per model, `--model name=path,ctx=N`); an EXPLICIT `-ctx` is always
`min(model context window, -ctx)`, unchanged since this doc was first written.

N-39 (docs/audit-2026-09-10.md): what happens with `-ctx` UNSET changed under this doc since then.
`6c3645d` ("fit-by-default context") wired `Plan()` into the unpinned default itself: unless
`--fit=off` or `-moe-cache-experts` is set, or the model's own context window is already ≤ 4096, an
unpinned load tries `min(model context window, 8192)` and uses whatever the fit probe lands on —
never less than the historical 4096, but often more, on a card with the headroom for it
(`backend/cuda/resident.go`'s `resolveCtxCapFit`/`fitDefaultCtx`). **4096 is now only a FLOOR** — the value
used when fit is off, disabled by `-moe-cache-experts` (that mode gives the elastic MoE expert-slot
cache first claim on free VRAM instead; growing ctx there measured a real regression, see
`resolveCtxCapFit`'s own comment), or when the fit probe can't get a usable free-VRAM reading — not
the unconditional default it was when this section was first written (`ca29d6c`). It was chosen
purely so a caller who never passes `-ctx` and never hits fit's path still never allocates deep-KV
VRAM; no measurement set it to 4096 specifically. The real per-card ceiling is typically much higher
still and worth measuring for your own model/quant: on an RTX 2070 SUPER (8 GB) with D7
(Qwen2.5-7B-Instruct) at `int4`, resident loads fine at `-ctx 20000` (7257/8192 MiB used) and fails
at `-ctx 24576` (needs 2.82 GB of KV, only 2.90 GB free) — a ceiling well above even fit's own 8192
candidate, left on the table for anyone who does not know to raise `-ctx` explicitly.

**A prompt beyond the ACTIVE cap (the resolved value above, whether `-ctx` set it explicitly or
fit-by-default did) is rejected with a clean HTTP 400
`context_length_exceeded` — there is no per-request fallback to the staged path.** This paragraph
used to say there was; that was true when written (`ca29d6c`, 2026-08-09) and stopped being true
once a later audit (R-10) found the fallback attempt produced a 500 leaking an internal "use the
staged path" hint on the stateless resident path, and replaced it with the clean 400 instead
(`internal/app/serveapp/openai.go`). The decline below is a DIFFERENT decision — whether the whole
model builds resident at all, made once at load — not a per-request prompt-length check.

The cap costs VRAM linearly and it is **not** small: **24.0 KB/position** on qwen2.5-coder-0.5b
(24 layers × 128 kvDim × K+V × f32) and **56.0 KB/position** on the 1.5B, so 32k positions is
0.79 GB and **1.88 GB** respectively. That is checked **at load**, immediately before the caches are
allocated and after the weights are on the device, so `free` means what is actually left for KV:

- **Configured cap that does not fit → hard startup failure**, naming the cost:
  `resident context 32768 positions needs 1.88 GB of KV (56.0 KB/position across 28 layers) but only
  0.37 GB is free …`. It is reported in the startup `decode path:` line and on `/health`, and
  `-require-backend` turns it into a **non-zero exit**. An operator who asked for a capability and
  cannot have it should not discover that as a latency mystery under load.
- **Default cap that does not fit → ordinary decline** to the staged path, as it always has. This
  path must not start failing to boot on deployments that never configured anything.

**Either decline is silent WITHOUT `-require-backend`:** the model loads and serves every
subsequent request over the CPU-staged path instead. Measured cost, D7 at `int4`, same box: **~15×
slower decode** (69.9→4.7 tok/s at depth 512, 48.9→3.2 tok/s at depth 4096;
a private task doc) — not a slope from the request depth, a flat cost of being on
the wrong engine.

Measured against the formula: at `-ctx 8192` the 1.5B's VRAM rose exactly **+224 MiB** over the
default, and at `-ctx 32768` **+1570 MiB** (predicted +1568). Depth measurements at these caps:
`docs/benchmarks.md`.

### …but that guarantee is about correctness, not speed

A missing kernel never silently produces wrong logits. It **can** silently produce a much
slower server, and the difference cost a day. Two fast paths decline *per call* and fall back
correctly but with nothing announced: the resident decode runner (`withResidency`) and the
batched prefill (`Prefiller`). The sharp case *was* `--backend cuda --quant int8int8` on a dense
model: it builds a **full resident decode path** — `ResidentActive` is true, decode runs at
~0.7× int4, everything looks healthy — and then every prompt took the sequential per-token
prefill, because the batched GEMV was int4-only. Measured on a 300-token prompt (0.5B, RTX 2070
SUPER): **TTFT 1.73 s vs 0.19 s (9×), 4.56 vs 0.22 CPU-seconds (20×)**, with no compute
hotspot — the CPU spin-waiting through 300 sequential launches. That specific decline is now
**fixed**: `gemv_w8a8_batched.cu` batches int8/int8int8/int4mix as well as int4 (§C6).

**What still falls back, as of 2026-09-05** (read off `prefillStaticDecline`, not from memory —
this list has been wrong before): a **native/f32 projection**; a **Gated-DeltaNet** model
(qwen3_5_moe / qwen3_next — recurrent state advances one token at a time and cannot be batched);
a K=V layer with no `v_norm` unit weight; and a model with the per-token debug seams armed
(`hidCapTaps`, `layerCap`), whose consumers expect one row per token. **MoE and Gemma-4 are no
longer on that list** — a MoE layer's FFN now runs per row off the batched residual, and per-layer
geometry and K=V are handled, so M26-class models take the batched path.

### The CPU-staged fallback inherits the resident quant — which can itself be a bad choice for CPU

Whichever decline above lands the model on the CPU-staged path, that path keeps whatever `-quant`
the resident config asked for. Measured on `nobara` (Ryzen 7 3700X — AVX2 only, no AVX-512/VNNI):
D7 (Qwen2.5-7B-Instruct) staged decode at `int4` is slow but normal, ~4-5 tok/s across depth
512-4096 (numbers above). The SAME staged path at `int8int8` did not finish a single depth-512
measurement (prefill + 40 decode tokens) in over 7 minutes before being killed. Not chased to a
root cause, but consistent with `aikit/linalg`'s own int8 dispatch preferring AVX-512 VNNI over
AVX2 (`quant_i8_tile_amd64.go`, `dot_i8_avx512vnni_amd64.go`) while int4's split-half kernel is
AVX2-native — this box has the latter tier, not the former. An operator who picked `int8int8` for
the resident config's own accuracy/VRAM tradeoff (a real, plausible choice — it is
`decode_bench_test.go`'s own default) and then drifts past the VRAM ceiling on a non-VNNI box gets
a fallback that is not just slow, it is close to unusable. Not measured on a VNNI box, so this may
be specific to non-VNNI CPUs rather than `int8int8` generally. Full numbers:

### Tensor-core fast prefill (2026-09-05) — default ON above 512 prompt tokens

Two kernels replace the batched-but-decode-shaped ones for prompt ingestion, and they are the first
CUDA prefill code NOT bit-identical to decode:

- **`attn_fused.cu`** (L2) — FlashAttention-style: one block per (head, 64-query tile), K/V streamed
  in 64-key tiles through shared memory as f16, QK^T and PV both on `mma.sync.aligned.m16n8k8` (the
  sm_75 shape; `m16n8k16` needs sm_80), softmax online in f32. No `BM × nKeys` score row is ever
  materialised, which is the O(M·K) traffic with an O(K) serial tail that `attn_batched` pays.
  Its shared memory is **constant in K**, so it is also immune to the 12,160-attended-key ceiling
  `checkPrefillShmem` enforces for the exact path.
- **`gemm_w4a8_mma.cu`** (L3) — a real GEMM on `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`,
  64×64 block tile, activation panel staged once in shared and reused across the block's N-slice,
  weights read once per block, each K step loaded into shared before the previous step's products run. The pack-time nibble permutation already yields four consecutive k
  per unpacked register, so B-fragments come straight from the packed weight word with no
  shared-memory transpose.

**Measured** (1.5B int4, RTX 2070 SUPER, driver 595.91.07): attention category **3.76×**, gemv
category **4.52×**, end-to-end prefill **3.91×** at K=3900 (5.451 s → 1.393 s) and **4.10×** at
K=512. Against Ollama v0.32.5 the overhead-free marginal gap at depth goes **12.1× → 3.16×** (1.5B)
and **14.5× → 1.89×** (0.5B).

**A reply can depend on the provenance of reused KV rows (measured 2026-10-02).** The fused kernels are start-offset-invariant (`TestPrefillStartOffset`: a prompt split across two prefill calls is bit-identical to one call when both run the fast
kernels). What differs is a prompt whose reused prefix was computed by the EXACT kernels (a short earlier request, below the floor, left rows in the slot) and whose remaining rows then run fast: a 3-token reuse of such rows shifted the first logits by 0.18 to 0.36 nat and flipped
a near-tied token (`measurements/mc4-candidate-cuda-2026-10-01.md`, ROOT CAUSE). Slot-level prefix reuse exists when several generations are in flight, so under concurrent load which request reuses which slot's rows is a race. `GOINFER_CUDA_FAST_PREFILL=0` (exact kernels) removes it:
every arm and schedule tested was then identical to the sequential reply. Since 2026-10-02 the decoder also declines a reuse of fewer than 64 tokens when the prompt will run the fast kernels (`decoder.declineShortLeadReuse`, via the `ResidentFastPrefill` capability this resident implements), which removes the short-lead case with fast prefill on; a longer reuse whose rows came from the exact kernels or the decode kernels is still a mix.

**Why there is a 512-token floor, and why it is not a round number.** These kernels are not
bit-identical — L2 uses f16 K/V with an online-rescaled softmax, L3 re-associates the cross-group
float sum — so they went through `completed/task-prefill-gap.md` §3's fidelity gate: both arms scored against
a CPU reference with f32 weights AND f32 activations, teacher-forced on the reference's own tokens.
The gate **fails at K=256** and **passes at 512, 1024 and 3900 on both bench models**, so short
prompts keep the exact path. At depth the fast path is *closer to the reference than the exact path
is* (hard flips 7 vs 10 and 8 vs 12 on the 1.5B). The floor is 512 because that is the shallowest
depth with a passing cell — a K=512 reference was generated specifically to avoid resting it on an
interpolation between the gate's standing 256 and 1024 cells.

`GOINFER_CUDA_FAST_PREFILL=0` is a complete undo; `=attn` / `=gemm` select one lever. The exact
path (`attn_batched` + `gemm_w4a8_exact` or `gemv_w4a8_rn`) remains bit-identical to the M=1 decode kernels, remains what
spec-decode verify and the parity gates run whatever this knob says, and still serves every shape
the fast kernels decline: head dims outside {64, 128}, M below the mma row floors, int8 bundles,
K not a multiple of 32, and every prompt below the floor.

**The exact path has tensor-core GEMMs too, for every weight kind.** `gemm_w4a8_exact.cu` (`int4`), `gemm_g32_exact.cu` (`Q4_K`,
`Q5_K`, `Q6_K` under per-32 activations, and the int8 rows of a `q4k` load, whose width is no multiple of 256) and
`gemm_w8a8_mma.cu` (int8) give every output of the rows GEMVs they stand in for bit for bit: the integer sums are exact, and the
first two replay the rows GEMV's float fold in its order. So none has a prompt floor or a fidelity gate, and `forceExactKernels`
does not turn them off; they need 16 rows, or 6 for `int4` and 4 for int8 under per-32 activations. Speeds:
`code-notes/cuda.md` § "gemmG32ExactMinRows", "gemmW8G32MinRows" and "gemmW4ExactMinRows".

**The lesson outlived the specific bug, and then repeated itself in a form nothing on this page
would have caught.** The batched pass allocates M-sized scratch, so it can pass every LOAD-time
check and still decline at CALL time on a long prompt: a 7B at `-ctx 8192` on an 8 GB card asked
for 2.28 GB against 1.96 GB free and fell back for **every prompt long enough to need the fast
path**, at 12.5 ms/token against 2.8. `PrefillPath()` reads static model properties and cannot see
M, so the startup line said `batched` throughout, and the only symptom was a slow benchmark cell.
Fixed by chunking the pass (`prefillChunked`, ≤512 rows, bit-identical); the report now states the
width instead of claiming "one pass". **A load-time report about a call-time-dependent property is
a check that cannot fail** — that is the general form, and it is worth more than the int8 case that
started this section.

Call-time declines are no longer entirely silent: `decoder.warnPrefillDeclined` prints one line the
first time a prefill falls back in a process. One line, not per request — enough to name the cause
without a log flood, and it exists because the fallback is *correct*, just slow, so it must not
fail the request.

The runtime now states both resolved paths, because a decline nothing announces is
indistinguishable from a slow machine:

- **serve prints the resolved `decode path` / `prefill path`** per model at load — the paths
  it got, not the ones requested.
- **`GET /health`** carries `decode_path`, `prefill_batched`, `prefill_path`, and `context_window` (the
  context cap a text request is actually held to — the resident KV cap when that is lower than the
  model's own maximum), and `vision` (whether image input is accepted). The same
  fields ride on each `GET /v1/models` entry as a **vendor extension** (extra keys on a schema
  goinfer does not own — the Go/Python/JS clients ignore unknown keys, but a strictly-typed
  decoder elsewhere may not; `/health` is the surface with no compatibility contract).
- **`--require-backend`** turns either decline into a **startup failure**, so a batch client
  fails at second zero instead of discovering a 9× under load. Opt-in: refusing to start by
  default would break existing deployments that are legitimately on the fallback.

The prefill report shares `prefillStaticDecline` with `prefillCore` rather than restating its
conditions, so the startup line cannot drift from the decline it describes. The residency
decline keeps its **reason** (`Model.ResidentDecline`) — module not built in, no usable device,
ineligible arch — because those three are fixed by three different actions and are otherwise
indistinguishable from outside.

MoE specifics: the router runs on-GPU and stays **f32** while the experts are int4. That is
deliberate — the router's output steers a *discrete* choice, so a quantization error near a
tie does not perturb the result slightly, it runs a different expert. The experts are
row-stacked into one buffer per projection and selected by indexing, which keeps the launch
geometry fixed no matter what the routing picks. The always-on **shared expert** (Qwen-MoE /
GLM / DeepSeek) is wired: both the ungated form and Qwen-MoE's sigmoid-gated
`shared_gate_combine` variant pack and dispatch like a routed expert's gate/up/down, and a real
load only declines here if the checkpoint's shared-expert shape disagrees with `sharedInter`
(N-39, docs/audit-2026-09-10.md — corrected 2026-09-16; this section previously said "not built
yet").

Everything off that path routes to the existing staged/CPU path automatically — never a
crash:

- **No NVIDIA driver / dlopen fails** → declines, falls back to CPU, one-line stderr note.
- **A family or checkpoint the resident path does not implement** → declines; runs staged or on the
  CPU (`docs/hardware-matrix.md` is the current list: Mamba-2 hybrids such as Nemotron-H and Granite-4.0-H,
  Gemma 4 E2B/E4B, and others). *Corrected 2026-10-02: this bullet used to read "MLA / Mamba / hybrid / vision".
  MLA and the DeltaNet hybrids are resident now, as the list above says, and a vision checkpoint is not a decline:
  its text decoder goes resident, and an image turn rides the `UploadKV` bridge — see `docs/multimodal.md`.
  A MoE with a shared expert no longer belongs on this list either — see above.*
- **Backend not built in** (`--backend cuda` on a binary without `-tags cuda`) → falls back
  to CPU with a note telling you to rebuild with `-tags cuda`.

## Correctness

The CUDA decode is gated **token-equivalent to the CPU decode** on a real q4_k_m checkpoint
under goinfer's 3%-near-tie rule (`TestRealForwardParity`, `TestBackendResidentWired` — the
latter drives the exact production `decoder.Load(cuda) → BuildResident → Forward` path). The
gate hard-fails on any position that diverges by more than 3% of the logit range, so the
shipped backend cannot silently regress.

MoE is gated separately by `TestMoEResidentParity` against `testdata/mixtral-tiny`, whose
required feature set is exactly `[moe]` — so a failure there is the MoE block and not some
other axis leaking in. That gate carries a **measured** control table (six deliberately
broken dispatch states) because the 3% rule alone proved **insufficient** on it: with random
fixture weights the experts are near-interchangeable, so a wrong expert contributes a
similar-magnitude random vector and argmax cannot see it. Two real bugs — the wrong expert's
down-proj, and `silu(up)*gate` instead of `silu(gate)*up` — sail past the argmax rule and are
caught only by the logit-cosine floor, which is calibrated to sit between the correct run
(0.999906) and the tightest surviving control (0.997687). Read the table before touching
either threshold.

See [`task-cuda-cgofree-spike.md`](completed/task-cuda-cgofree-spike.md) for the full evidence
(ldd/driver-only proof, the measured executor tax, the kernel tuning), and
[`task-cuda-b-ship-checklist.md`](completed/task-cuda-b-ship-checklist.md) for the release plan.

## Running on a GPU — the user-facing summary

Moved here from the README (2026-08-27), unchanged. How to select a backend, what each one needs,
and what ships in the released binaries.

## Running on a GPU

The default build is pure-Go CPU. Three **opt-in** GPU backends accelerate decode.
Each lives in its own submodule with its own binaries under `<submodule>/cmd/` — the
pure-Go root module never imports them, so `go install …/cmd/serve` and any SBOM of the
root stay free of webgpu/purego/gocudrv (audit M-19). The `serve` and `chat` binaries
exist in each flavor:

| Backend | Binary (server / REPL) | Platform | cgo |
|---|---|---|---|
| WebGPU | `./backend/webgpu/cmd/serve`, `./backend/webgpu/cmd/chat` (`-tags gpu`) | any GPU (Metal / Vulkan / DX12) | yes (confined to the `backend/webgpu` submodule) |
| CUDA | `./backend/cuda/cmd/serve`, `./backend/cuda/cmd/chat` (`-tags cuda`) | NVIDIA — Linux x86-64 (compiles for Windows, not yet run there) | **no** — `CGO_ENABLED=0`, dlopens the driver |
| Metal | `./backend/metal/cmd/serve`, `./backend/metal/cmd/chat` | Apple Silicon | **no** — `CGO_ENABLED=0`, purego / Obj-C |

The native **CUDA** and **Metal** backends need only the platform's GPU driver —
**no CUDA toolkit, no Xcode, no Python, no cgo** — and are selected at runtime with
`--backend`.

> **Upgrading from ≤ v0.9.x?** The old `go build -tags cuda …/cmd/serve` (the *root*
> command) no longer enables a backend — since v0.10.0 the root is pure-Go and the tag is a
> no-op. Build the **submodule entrypoint** instead (the commands below). Passing a backend
> tag to the root now fails the build with a message pointing here, rather than silently
> producing a CPU binary.

**Out-of-tree** (you `go get` goinfer, no checkout) — build the submodule entrypoint by its
full module path; nothing else is needed:

```bash
# CUDA server / REPL
CGO_ENABLED=0 go build -tags cuda github.com/townsendmerino/goinfer/backend/cuda/cmd/serve
CGO_ENABLED=0 go build -tags cuda github.com/townsendmerino/goinfer/backend/cuda/cmd/chat
# WebGPU (cgo)
go build -tags gpu   github.com/townsendmerino/goinfer/backend/webgpu/cmd/serve
# Metal (darwin; the module is darwin-gated, so no -tags)
go build             github.com/townsendmerino/goinfer/backend/metal/cmd/serve
```

**In-tree** (a checkout) — run straight from the submodule; its `go.mod` resolves the root
via a `replace`, so no workspace setup is needed:

```bash
# NVIDIA — cgo-free native CUDA
cd backend/cuda && CGO_ENABLED=0 go run -tags cuda ./cmd/serve --backend cuda \
    --model ~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf     # or ./cmd/chat for the REPL

# Apple Silicon — cgo-free native Metal (darwin-gated; no -tags needed)
cd backend/metal && CGO_ENABLED=0 go run ./cmd/serve --backend metal --quant int8int8 \
    --model ~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
```

### What ships

goinfer's CUDA backend is `CGO_ENABLED=0` with **driver-only linkage**: it dlopens `libcuda` and
carries **932 KB of embedded PTX**. It ships no cuBLAS, no cuDNN, no CUDA runtime — `ldd` on the
binary lists no CUDA library at all.

| | ships | on disk |
|---|---|---|
| goinfer (`backend/cuda/cmd/serve`) | one static binary | **14.6 MB** |
| Ollama v0.32.5 (linux-amd64) | binary + bundled CUDA v12 **and** v13 toolchains | **2.1 GB** (1.42 GB download) |

**Why one small artifact covers every card: goinfer ships PTX, not SASS.** PTX is
architecture-portable, and the driver compiles it for whatever GPU is present. Precompiled kernels
must ship per GPU architecture *and* per toolkit version — most of the peer's bulk is exactly that
(`libcublasLt` alone is 752 MB, fat-binaried across compute capabilities).

**What each side pays for it.** Bundling a toolkit buys ahead-of-time-tuned kernels and no
first-run compile, at the cost of size — a real engineering tradeoff, not waste. Shipping PTX costs
a **one-time JIT at startup**, and makes you depend on the driver's compiler rather than a pinned
toolkit, so a driver upgrade can change generated code where a bundled toolkit is reproducible.
Measured (RTX 2070 SUPER, driver 595.58.03, qwen2.5-coder-0.5B, process start → `/health`,
median of 3 at `8b6aa1f`) — **on the pre-2026-08-25 driver stack; the JIT cost in particular is a
property OF the driver's compiler, so this table re-measures with the rest**:

| | time to ready |
|---|---|
| cold — CUDA JIT cache cleared | **4.94 s** |
| warm — cache present | **4.09 s** |

The JIT costs **~0.85 s, once**: the driver caches the result (916 KB) and later starts pay nothing.
Both engines need an NVIDIA driver; neither needs a CUDA toolkit at build or run time.
