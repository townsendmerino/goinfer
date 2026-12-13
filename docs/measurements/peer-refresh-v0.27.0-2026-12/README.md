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

### Amendment, 2026-12-13: the RTX 2070 SUPER machine (the CUDA cells), before its first timed cell

Filled in before any timed cell on this machine; nothing below changes a band, a bar, a cell or a guard. The x86 CPU cells
on the same machine are not in this run (they need the clock boost switched off, which is the maintainer's), and are owed.

**Correction to "Why".** The 2026-11-20 CUDA rows were read on driver 595.112.07, as their record says
([`peer-reanchor-2026-11-19`](../peer-reanchor-2026-11-19/README.md), "What differs from 09-29"), not 595.91.07.

**The machine.** An RTX 2070 SUPER (8 GB) on driver 620.70.06 (the script stops on any other); an AMD Ryzen 9 5900XT
(16 cores, 32 threads, boost on: these are GPU cells); 64 GB of DDR4 whose four modules all read a configured speed of
**2,133 MT/s** (`udevadm`; the firmware memory profile off since the boot of 2026-12-12 19:39:58 PST, the maintainer's
decision of 2026-12-13 after a host memory fault at 3,600 MT/s, `pt2-cuda-upload-overlap-soak-2026-12` README, its last
two sections; the script stops on any other speed); kernel 7.3.4; a desktop session logged in, whose compositor holds
118 MiB of the card.

**What that means for comparison with the 2026-11-20 rows.** Those rows were read on another driver (595.112.07), another
CPU (a Ryzen 7 3700X, replaced on 2026-11-30) and the memory at another speed. A row here and its 2026-11-20 row are two
machine states as well as two goinfer builds and two peer releases. A movement between them is reported as moved and is not
attributed to any one of those. The host memory speed bears most on the two MoE cells, whose experts are uploaded to the
card from page-locked host memory; the four small models run resident on the card. The bridge arm (Ollama 0.32.5 at
1.5B, 128 tokens) is the one same-session reading of how much of a row's move is Ollama's.

**1. Harness.** #1724, run as `repotool` built from a clean detached worktree at `50e68f1d8` (sha256 `f9ec32af…`), from
that worktree. The first-token token gate is #1724's: an arm is void when any request gave no first token, when the engine
reported no prompt-token count, or when the lowest reported count is under half the calibrated prompt (floor 10).

**2. Pins.**
- **goinfer:** the `v0.27.0` tag (`3e61316ee`) from a clean detached worktree; `serve-cuda` built there with
  `CGO_ENABLED=0 go build -tags cuda ./backend/cuda/cmd/serve` (go 1.27.2), sha256 `14b0c8cc…`. aikit v2.2.1 (`go.mod`).
- **Ollama v0.40.22** (the latest release on 2026-12-13): the release's `ollama-linux-amd64.tar.zst`, its published sha256
  checked, unpacked under `~/goinfer-bench/peers/`; the binary's sha256 `7928c23f…`. Its own model store, made of
  copy-on-write copies of the five tags these cells use (`q05`, `q15`, `q7b`, `p3m-local`, `m26q4km`) from the 0.32.5 store,
  so both releases read blobs of the same digests; the old store is untouched.
- **Ollama 0.32.5** (`~/ollama-0325`, its own store), as `ollama_old`: the bridge arm only.
- **llama.cpp v1.1.1** (the latest release on 2026-12-13, commit `1579b025`), built for this card: `GGML_CUDA=ON`,
  `CMAKE_CUDA_ARCHITECTURES=75`, Release, nvcc 12.6.85 with a gcc 13.4 host compiler and `-allow-unsupported-compiler`,
  run paths to the same CUDA 12.6 libraries: the options of the `a37cc46` build behind the November rows. One addition:
  the CUDA 12.6 toolkit on this machine has no `nvml.h`, which v1.1.1 includes, so the driver package's copy (from
  `cuda-nvml-devel` 13.2.51) is on the include path; NVML is loaded at run time. `llama-server` sha256 `edbb6351…`; the
  build options are in its `CMakeCache.txt`, which the harness records. The old build stays where it was.
- **Checkpoints,** all on local NVMe under `~/models` (the script refuses an archive path): the 0.5B, 1.5B and 7B Qwen
  `Q4_K_M` GGUFs and Phi-3 mini's `q4` GGUF, the same files to every engine, goinfer at `int4` (Phi-3 mini at `q4k`); the
  26B as goinfer's `int4` bundle against the `Q4_K_M` GGUF to both peers (an architecture comparison, as in November); the
  35B's `Q4_K_M` GGUF to both engines, goinfer loading its `int4` CUDA sidecar.

**3. Fit checks** (2026-12-13 11:11–11:13 PST, the serve binary and the flags each load is started with), every load
`cuda-resident`:
- 0.5B, 1.5B, 7B at context 4,096: 4 KV slots each; Phi-3 mini (`q4k`): 2 KV slots (4 asked for); the same four with
  `-require-backend` for the first-token cells.
- The 26B at context 2,048: 1 conversation; its expert cache capped by free VRAM at 52 slots a layer (3.52 GiB).
- The 35B at context 32,768 (the long conversation): 1 conversation; weights 18.66 GiB, KV 1.25 GiB; its expert cache
  capped at 39 slots a layer (3.75 GiB).

**4. How the cells run** (`run-cuda.sh` here, under the exclusive timing lock; the harness's defaults: 3 runs a decode
cell, 6 requests a first-token cell, `BENCH_MAX_LOADAVG=1.0`, the zero swap bar, `BENCH_SWAP_VOID_STOP=3`). Before each
step it drops the page cache of every checkpoint (the November sweep's `evict_cache.py`) and waits for the 1-minute load
to settle under 0.8, as November's script did.
- `dense`: decode at 128 tokens for 0.5B, 7B and Phi-3 mini; the same for 1.5B with `ollama_old` as a fourth arm (the
  bridge); decode at 3,900 for all four; first token at 512 and 3,900 for all four. Engines goinfer, Ollama, llama.cpp.
- `moe`: the 26B's decode at 128 and first token at 512 (context 2,048); then the 35B's long conversation.
- **The long conversation** (`lc_pass` in the script): the four served requests of the PF0 set
  ([`pf5b-cuda-upload-overlap-2026-12-10`](../pf5b-cuda-upload-overlap-2026-12-10/README.md), "Served"): a cold prompt
  of 16,375 tokens, 8,177 appended, 2,069 appended, then the 26,623-token prompt again for 64 tokens; `/v1/completions`,
  greedy, seed 1; one token out for the first three. One pass is one server start and the four requests; the order is
  goinfer, llama.cpp, llama.cpp, goinfer. goinfer is started as those records started it (`-ctx 32768 -backend cuda
  -moe-cache-experts`), llama.cpp with `--ctx-size 32768` and no `-ngl` (the harness's rule for a MoE: llama.cpp places
  the layers itself). The prompts' sha256 are pinned in the script. Seconds a request is curl's total time. r = llama.cpp's
  seconds ÷ goinfer's, one pair a block (first goinfer pass with the first llama.cpp pass, second with second); a request is
  AHEAD (both pairs above 1.03) or BEHIND (both below 0.97) only when both pairs agree, LEVEL when both are inside 0.97–1.03,
  AMBIGUOUS otherwise. Each pass is a cell for the void rule (`repotool void-rule`: start with load at most 8.0 and
  `MemAvailable` at least 20,388 MiB, the 35B's fit figure; void on any swap growth while it runs); a void pass re-runs in
  place and three in a row stop the step. Each pass also records the server's peak `VmHWM`, its peak `VmSwap` and its peak
  device memory, once a second, reported beside the times.
- **The smoke part** runs first and is not timed: each engine loads and answers once (0.5B decode with all four arms,
  0.5B first token, the 26B decode, one long-conversation pass an engine). It skips the idle gates, since nothing in it is
  graded.

**5. Estimated wall,** from November's step walls scaled to these cells (a-dense 727 s for 27 engine-cells, b-controls
457 s for 12, d-prefill 61 s for 4, c-26b 743 s) and the PF records' served passes (about 2 minutes a goinfer pass and
2.5 a llama.cpp pass with the load): `dense` about 45 min, `moe` about 40 min. Both by day (each under 2 hours, so not a
night case); start and expected finish below, as each part starts.

**6. Smoke checks, the first untimed cells** (2026-12-13 11:26–11:39 PST; `results` of the `smoke` part, not graded):
- **Every engine loaded and answered** with token gates `ok` and whole memory readings: the 0.5B decode with goinfer,
  Ollama v0.40.22, llama.cpp v1.1.1 and Ollama 0.32.5; the 0.5B first token with the three engines; the 26B decode with the
  three (goinfer from its bundle, `cuda-resident (int4)`; both peers placed the GGUF themselves).
- **The long conversation, one pass an engine.** goinfer's four replies hashed as PF5b's served cell did for r1–r3, and
  llama.cpp's pass ran all four requests. llama.cpp counts each prompt one token shorter than goinfer (16,374 against
  16,375), returns an empty text for r1's one token, and stops r4 at 60 tokens. llama.cpp's first pass was void
  (system swap grew 147 MB during it, while it read its 21.7 GB GGUF) and its re-run was valid. That void-and-re-run is
  the registered rule working, and the rule stays as it is.
- **One reply differed, and why is not known.** goinfer's r4 text in the smoke pass (`3c6c6a1b38a5bd5b`) is not the
  reference text of PT2's served cells (`911c867b688b927a`, 28 of 29 there), and r1–r3 matched. Two re-checks on the same
  binary gave the reference text: one without `seed` (as PT2 sent it), then with `seed: 1`, and one with every request
  at `seed: 1` (as these cells send). So the seed is not the cause. The smoke pass's expert cache held 52 slots a layer and
  both re-checks 48: free VRAM moved as the desktop compositor's share of the card grew from 118 to 156 MiB, and the
  52-slot pin asked for in the second re-check was capped to 48. Whether the slot count alone changes r4's text, or this
  was one more wrong result on this machine at 2,133 MT/s, is not shown. It is listed for the maintainer. Each timed pass
  records its four hashes against these references, and a differing one is listed. No pass is re-run because of a hash.
- **The idle gate.** The first smoke attempt waited out its 10-minute settle and was stopped by hand: another job on the
  machine (an archive extraction onto the archive disk, not part of this run) held the load near 2–3. The smoke part
  then ran without the idle gates, as above. The timed parts keep them and start only after that job ends.
- **The expert-cache slot count follows free VRAM at load** (52, 48 or 39 slots a layer on the 35B today, 52 on the 26B),
  as the fit plan says it does. Each timed cell's serve log records its own count, and the record lists it.

### Second amendment, 2026-12-13 13:11 PST: the 26B's 512-token prompt, before its first-token cell

The harness at `50e68f1d8` has calibrated 26B prompts at 128 and 8,000 tokens only, so the registered 26B first token at
512 failed at once (`no prompt for M26:512`). That is a gap in this machine's run plan, which the smoke checks did not
exercise; no cell was measured. The prompt was calibrated by the harness's own tool (`repotool bench-prompts-calibrate`,
the v0.27.0 serve binary, the 26B bundle, context 2,048) into a copy of the harness's prompt file, so the harness stays
at its pinned commit: `M26:512` is the same `essay-v2` format as every other prompt and counts 514 tokens; every other
entry of the copy equals the harness's own. The entry is [`prompt-m26-512.json`](prompt-m26-512.json); the whole copy's
sha256 is `4f07c0bf…54a67`, and `run-cuda.sh` checks it and passes it to the `t-26b` step as `BENCH_PROMPTS`. Nothing
else in the cell changes: 6 requests an engine, the first-token token gate, the registered bands.

### Third amendment, 2026-12-13 13:20 PST: the 26B first token's Ollama arm, before its re-run

The `t-26b` step ran at 13:15 PST. Its goinfer arm is valid. Its Ollama arm did not load: the first-token harness sends
Ollama `num_gpu` 99 on a GPU cell (every layer on the card) unless told otherwise, and the 26B's 16.8 GB does not fit on
an 8 GB card, so Ollama's runner stopped with `cudaMalloc failed: out of memory`. The 26B decode cell sent no `num_gpu` and
left the split between card and host to Ollama, which is how Ollama runs the model by default. Sending 99 there was this
machine's run plan's error, not a limit of Ollama's. Its llama.cpp arm then voided three times in a row on system swap
growth (+2.0, +30.4 and +2.6 MB), which stops the step, and it is reported VOID.

The Ollama comparison is re-run as `t-26b-ollama`: goinfer and Ollama, interleaved in one session as every cell is, the
same calibrated prompt, 6 requests an engine, `-ollama-num-gpu 0` so that Ollama places the model itself, as in the
decode cell. The goinfer arm of the first `t-26b` is kept in its record and not graded, since its pair was never run.
llama.cpp is not re-run: its arm stopped on the void rule, and only a void cell re-runs, which three in a row ends.

## Results

None yet.
