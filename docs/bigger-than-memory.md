<!-- Moved verbatim from the README on 2026-09-30 (links re-pointed, smoke markers dropped:
     the README keeps the runnable commands and the CI check on them). -->

# Running a model bigger than your RAM — or your GPU

A 20-35B-class MoE does not fit in 16 GB of RAM, or on an 8 GB GPU; goinfer's load-time fit and
swap guards price the load before allocating, refusing an over-RAM resident load (and naming
`-stream-weights`) and automatically engaging the GPU expert cache when routed experts exceed VRAM.
The RAM-overflow and GPU-overflow examples below both use the checkpoint this project actually
validates at that size, rather than a size class with nothing behind it to download:

```bash
# a 20-35B-class MoE, real and resolvable — goinfer-chat models for the full entry
goinfer-chat pull gpt-oss-20b
```

```bash
# the flag to reach for whenever the checkpoint file is larger than about half your physical RAM
goinfer-serve -stream-weights -weight-cache 6 -model ~/models/gpt-oss-20b-MXFP4.gguf
```

Resident memory is then capped near `-weight-cache` rather than the model size, because only the
experts a token actually routes to are resident. Measured on an M1 Pro / 16 GB with a 21 GB
35B-A3B (a different checkpoint at the same size class — the mechanism is the same either way):
without the flag, **+7.8 GB of swap in five seconds**; with it, RSS peaked at **8.95 GB** and fell
back to 2.7 GB, with zero swapouts
([`docs/measurements/cold-user-2026-09-06.md`](measurements/cold-user-2026-09-06.md),
scenario D).

**Update on `gpt-oss-20b` specifically: its one-time sidecar transcode now streams (S2,
2026-09-23) and a real run showed swap-used flat throughout** —
[`docs/measurements/transcode-streaming-2026-09-23.md`](measurements/transcode-streaming-2026-09-23.md).
That run did not finish end-to-end (this machine's free disk ran out mid-write, an unrelated
capacity limit, not a memory one), so treat this as strong evidence rather than a completed proof
until a disk-headroom-permitting rerun confirms the finished bundle byte-identical to a resident
build. **Every other family now streams its transcode too**: the five that used to build resident
first (gemma4, laguna, granite, nemotron, llama4) moved over in `d46fd746` and `e04dd80e`, and the
resident-build fallback was deleted on 2026-09-24. gemma4's streamed bundle was measured
byte-identical to the resident build's on the real 26B-A4B (peak anonymous RSS 1.61 GB against 18.1
GB resident; `e04dd80e`), and the tiny-fixture gates in `internal/runtime/prequant/stream_families_test.go`
check that every family's stream carries all its layers.
`GOINFER_SWAP_GUARD`'s load-time half (armed by default) still aborts a load if swap grows too far,
though a real run on gpt-oss-20b (before its S2 fix) found it does not always hold the line
unassisted under a fast enough burst
([`docs/measurements/swap-tripwire-2026-09-22.md`](measurements/swap-tripwire-2026-09-22.md)).

**Both `goinfer-serve` and `goinfer-chat` take `-stream-weights` and `-weight-cache`.** They share
one model-loading flag set and sidecar path (`goinfer-chat --stream-weights --weight-cache 6 --model …`),
so the same memory cap holds in an interactive or single-shot CLI run.

**On cuda/metal, GPU means fully resident, full stop.** Neither backend has a partial/"staged"
GPU path (R9, [`docs/measurements/cold-user-2026-09-06-nobara-pc.md`](measurements/cold-user-2026-09-06-nobara-pc.md)):
a model or architecture that does not build the resident runner declines straight to CPU, at
whatever quant you asked for. A dense model bigger than your card has no partial-GPU story here —
only `-stream-weights` (above, RAM-side) or the CPU. **A MoE does**, and that is
`-moe-cache-experts`: the non-expert core stays resident while a slot cache of the experts a
token actually routes to streams host→VRAM per token on demand, so the whole model never needs
to fit VRAM. Measured on this project's own most-benchmarked checkpoint at this size,
`gemma-4-26b-a4b` (26B-A4B, 128 experts top-8; [`docs/benchmarks.md`](benchmarks.md) §B4/§B4.1),
on an RTX 2070 SUPER 8 GB: **48.0 tok/s** at ctx 2048 (2027-01-01,
[`docs/measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md`](measurements/peer-refresh-llamacpp-1.3.0-2027-01/README.md)), with every expert run on the GPU
(50.2 on 2026-11-20, on an older driver, with the expert cache at 41 slots a layer;
[`docs/measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md) cell c) — capacity-bound
(PCIe host→VRAM streaming), not a kernel or MoE deficiency:

```bash
# the checkpoint this project has the most measurements on at this size
goinfer-chat pull gemma-4-26b-a4b
```

```bash
# default-on when routed experts exceed free VRAM; -moe-cache-experts forces it on
goinfer-serve -backend cuda -moe-cache-experts -model ~/models/gemma-4-26B_q4_0-it.gguf
```

**On both CUDA and Metal, the expert cache is the default for a routed MoE whose experts do not fit.**
When a routed MoE's dense weights fit in GPU memory and its experts do not, both backends turn the
expert cache on with no flag (`goinfer-chat fit` prices the cached load the server will make), while
a MoE that fits stays fully resident. On CUDA, slots stream from pinned host memory over PCIe; on
Metal, slots are sized up to 64 per layer from unified memory and each miss reads from the model file
straight into its slot with no host copy. `-moe-cache-experts=false` declines an over-budget MoE to
the CPU path instead, and `-moe-cache-slots N` picks the count yourself:

```bash
# Qwen3.6-35B-A3B at int4 (20 GB) on a 16 GB Mac: 64 slots a layer, about 4.2 GiB of them
goinfer-serve -backend metal -model ~/models/qwen3.6-35b-a3b-int4.giw
```

**Host memory for the expert cache: `-moe-experts-unpinned`.**
- `-moe-cache-experts` keeps a page-locked host copy of every routed expert, about 12 GiB on gemma-4-26b, so that the per-token DMA reads
  pinned memory.
- On a box where that copy does not fit, `-moe-experts-unpinned` holds no copy. It writes the packed experts to a file beside the model
  (unlinked while mapped; the directory must not be tmpfs) and uploads the slots from that file's pageable pages.
- **It is slower by design.** Measured on the RTX 2070 SUPER with gemma-4-26b: decode **0.82x** at short context and **0.75x** at 4,096
  keys, for 12,251 MiB of host memory saved
  ([`measurements/mem10-2026-11/ab-registration.md`](measurements/mem10-2026-11/ab-registration.md), "Reading").
- Off by default. The load's memory refusal names it when the pinned copy is what does not fit, and only then.
- **Inkling 2 from its `.giw` sidecar** writes no file: the slots upload straight from the sidecar's mapping, and each filled slot's int4
  words are put in the GPU's nibble order on the card. On Inkling-2-Mini (RTX 2070 SUPER, 38 slots) against the packed file: load 2.7 s
  instead of 52–236 s, file-backed memory 13.9 GB instead of 28.0 GB, no 13.8 GB file on disk, and decode 12.35 against 13.12 tok/s
  (0.94x), with the same greedy tokens. Other families still use the packed file.

```bash
goinfer-serve -backend cuda -moe-cache-experts -moe-experts-unpinned -model ~/models/gemma-4-26B_q4_0-it.gguf
```

`gpt-oss-20b` (`goinfer-chat pull gpt-oss-20b`; 12 GB at native MXFP4) is a second real option at
this size class — its own CUDA resident gate is measured on an 8 GB card too, see
[`capability-matrix.md`](capability-matrix.md)'s gpt-oss row — with `-moe-cache-experts` results not yet as
thoroughly measured as gemma-4-26b-a4b's.

Back to the [README](../README.md).
