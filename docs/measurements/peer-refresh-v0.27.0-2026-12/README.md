# Peer refresh at v0.27.0: first token, decode and peak memory against Ollama, llama.cpp and mlx-lm (registered 2026-12-11)

**Status: RULES REGISTERED 2026-12-11, before any run. No cell is timed until the block "Filled in before the first timed cell"
below is complete for that machine,** as a dated amendment. Results go under *Results*. A bar that turns out wrong gets a dated
amendment with its mechanism, not an edit.

**Why.** The published peer rows are older than the code and the peers they describe. The CUDA rows were read on 2026-11-20 on
driver 595.91.07 ([`peer-reanchor-2026-11-19`](../peer-reanchor-2026-11-19/README.md)); the card now runs 620.70.06, and a driver
change needs a deliberate re-anchor. The Metal rows are from 2026-10-08 and 2026-10-17. The x86 CPU rows were read on a Ryzen 7
3700X, and the machine now has a Ryzen 9 5900XT. Every one of them is decode at a short context, while v0.26.0 and v0.27.0 mostly
changed the wait before the first token. The peers moved too: on 2026-12-11 the latest releases were Ollama v0.40.22, llama.cpp
v1.1.1 and mlx-lm v0.32.2, against the 0.32.5, `a37cc46` and 0.31.3 the rows were read with. Maintainer decision, 2026-12-11:
refresh the rows at v0.27.0, and have the website show first token, decode and peak memory.

**Question.** For each model and machine below, where does goinfer v0.27.0 stand against each peer's current release on
(1) seconds to the first token, (2) decode tokens a second, and (3) peak memory?

## Inherited unchanged

From [`peer-reanchor-2026-11-19`](../peer-reanchor-2026-11-19/README.md) and, through it,
[`peer-sweep-2026-09-29.md`](../peer-sweep-2026-09-29.md):
- the ratio r (goinfer ÷ peer for decode, peer ÷ goinfer for first token), and the bands: AHEAD (every pair above 1.03), LEVEL
  (every pair in 0.97 to 1.03), BEHIND (every pair below 0.97), AMBIGUOUS-HIGH or -LOW otherwise; every pair decides, never the mean;
- the 5% run-to-run spread cap, 3 pairs a decode cell (8 completions of 64 tokens a run) and 6 requests a first-token cell;
- the token gate and the decode-path gate (a GPU cell decoded on the CPU is VOID), servers restarted between engines, the same
  seed, context and sampling fields sent to every arm, greedy, and a run refused when the arms' quant classes differ;
- the cell validity rule of 2026-11-08 ([`noise-registry.md`](../noise-registry.md) §8): a void cell re-runs in place, three
  voids in a row stop that step and its cells are reported VOID.

## What is new here

- **Peers at their latest release on the day each machine runs,** installed beside the old ones. Version, build flags and binary
  hash are recorded; llama.cpp is built for the backend of the cell.
- **A bridge arm.** On each machine the 1.5B decode cell at 128 tokens also runs the old Ollama 0.32.5. It is reported, not
  graded: it says how much of a row's movement is the peer's.
- **First token on every model,** with a llama.cpp arm. The harness's first-token mode drives goinfer, Ollama and, on Metal,
  mlx-lm today (`cmd/repotool/bench_peer_prefill.go:bppTTFT`); the llama.cpp arm is a precondition below.
- **Peak memory, a new metric.** Host: on Linux the sum of `VmHWM` over the engine's process tree, read as the server exits; on
  macOS the peak physical footprint of the engine's processes, not resident size. Device, on CUDA: the peak of the engine's
  per-process memory from `nvidia-smi`, sampled once a second. Reported as each engine's MiB. Labelled LOWER or HIGHER only
  when every run differs by more than 5% in the same direction, LEVEL otherwise. A cell that is void for speed is void
  for memory too.
- **x86 CPU: clock boost off, each engine at its default thread count,** as in the December comparisons
  ([`ks16-x86-llamacpp-2026-12-05`](../ks16-x86-llamacpp-2026-12-05/README.md)), so the clock holds under 32 busy threads.
  Every published x86 row says so. Boost on, the shipped default, is a different condition and is not read here.
- **A long conversation on a large MoE,** on CUDA: the four served requests of the v0.27.0 notes on Qwen3.6-35B-A3B (a cold
  prompt of about 16k tokens, about 8k added, about 2k added, then the same prompt again), goinfer and llama.cpp, A B B A, two
  passes an engine. Seconds a request, each pass reported; a request is AHEAD or BEHIND only if both pairs agree outside 0.97
  to 1.03.

## Cells

| machine | models | first token at | decode at | engines |
|---|---|---|---|---|
| RTX 2070 SUPER (8 GB), CUDA, driver 620.70.06 (the run stops on any other) | Qwen2.5-Coder 0.5B, 1.5B, Qwen2.5 7B, Phi-3 mini (`q4k`) | 512, 3,900 | 128, 3,900 | goinfer, Ollama, llama.cpp |
| the same | Gemma 4 26B-A4B (context 2,048) | 512 | 128 | the same |
| the same | Qwen3.6-35B-A3B, the long conversation | four requests | | goinfer, llama.cpp |
| Ryzen 9 5900XT, CPU only (the GPU hidden), boost off | 0.5B, 1.5B, Phi-3 mini (`q4k`) | 512, 3,900 | 128, 3,900 | goinfer, Ollama, llama.cpp |
| the same | 7B; gpt-oss 20B | 512 | 128 | the same |
| Apple M1 Pro (16 GB), Metal | 0.5B, 1.5B, Phi-3 mini (`q4k`) | 512, 3,900 | 128, 3,900 | goinfer, Ollama, llama.cpp, mlx-lm |
| the same | gpt-oss 20B; Gemma 4 26B-A4B | 512 | 128 | goinfer, and each peer that loads the model in 16 GB |

A peer that cannot load a model on a machine is recorded as that, with its error, and the row is published as goinfer alone.

## Decision rule and use

This run decides no change to the code. It decides what is published.
- **Every graded row is published,** on `docs/benchmarks.md` and the website, BEHIND rows included, with its date, versions and
  condition. A VOID row is listed as void. No row is re-run because of its outcome; only a void cell re-runs.
- **AMBIGUOUS rows** are published with both pair values and no claim. Nobody resolves one by a re-run without a named mechanism.
- **The old rows** move to `docs/legacy-benchmarks.md` verbatim when their replacements land.
- **A BEHIND row at first token or on the long conversation** becomes a ranked row in the speed work's ledger. It is not a
  reason to change this registration.

## Tier, stopping rule and cost

- **Tier:** day or night by machine (below). **Testing tier 2:** these are published peer ratios, and a peer ratio exists only
  on released models served end to end, which tiers 0 and 1 cannot produce.
- **Interleaving:** by the harness, A B B A, one session a machine, under that machine's exclusive timing lock.
- **Stopping rule:** fixed N as above, no early stop.
- **Reused readings:** none. Every arm changed (the tag, the driver, the CPU, or the peer's version).
- **Never-swap:** each server's own `VmHWM` and peak `VmSwap` (Linux) decide; system swap is context only.
- **Budget,** to be replaced by an estimate from the fit-check amendment (cells × runs × the November sweep's recorded cell
  times): CUDA two jobs of at most 3 hours (the dense models; the two MoE models), night queue, case (b). x86 CPU one job of at
  most 3 hours by day, with the maintainer switching boost off before and on after. The Mac one night job of at most 3 hours,
  case (a): the fit guard refuses these loads while desktop apps are open.

## Filled in before the first timed cell (a dated amendment a machine)

1. **Harness** (ordinary engineering, merged first): a llama.cpp arm in the first-token mode; the peak-memory readings above
   for every engine; the grader, a copy of the November one with the memory label added, reproducing November's graded rows
   from November's files.
2. **Pins:** goinfer at the `v0.27.0` tag from a clean detached worktree, the served binaries' sha256, aikit's version from
   `go list -m`; each peer's version, build and binary hash; each checkpoint's path on fast local disk and its quant class.
3. **Fit checks:** every load each job makes, by the server's own plan with the job's flags, and the result. A load that is
   refused is not queued.
4. **Estimated wall** for each job, as a start and an expected finish time.

## Results

None yet.
