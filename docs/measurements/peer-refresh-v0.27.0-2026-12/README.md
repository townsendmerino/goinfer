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

### Fourth amendment, 2026-12-13 17:27 PST: the retry of this machine's four VOID cells, before it runs

The maintainer asked at 17:17 PST for the four VOID cells to be retried once: phi3-mini's first token at 512 (llama.cpp),
the 26B decode (llama.cpp), and the 26B first token (llama.cpp and Ollama). The photo server's two containers are
**stopped**, not paused, for the retry and started again after it (the maintainer's decision, 2026-12-13 about 14:52 PST).
In the first run, the largest swapped process was the paused photo server. Nothing else changes: the same pins, the
same fit checks, eviction and settle, the same bands, the zero swap bar and `BENCH_SWAP_VOID_STOP=3`. A cell that voids
three times in a row in the retry is reported VOID with its reason and is not retried again without the maintainer.

**Why the 26B first token read no timings, on both peers.** Re-checked by hand on this machine, untimed, under the shared
timing lock. The 26B thinks by default through Ollama v0.40.22's `gemma4` parser and through llama.cpp v1.1.1's
reasoning parser. A one-token request therefore generates the thinking-channel opener, and both parsers drop it.
Ollama's whole stream is one chunk:
`"message":{"content":""},"done":true,"done_reason":"length",…,"eval_count":1`. llama.cpp's is `delta.content: null`,
`finish_reason: "length"`, then `usage.completion_tokens: 1`, with no text. At four tokens, both stream the next token as
thinking text. The harness at `50e68f1d8` marked a first token only on text, so every request read "no first token". In
the first run, llama.cpp's arm stopped on swap voids before this showed; it would have voided on the token gate as well.

**The harness for the 26B first-token step** is PR #1747 (commit `c63057654`). When no chunk carries text, it times the
first chunk in which the engine counts a generated token, and it records how many requests were timed that way
(`first_token_by_count`). A request with text is timed as before. It was built from a clean detached worktree at
`c63057654` with go 1.27.5 (the registered harness was built with 1.27.2); `repotool-c63057654` sha256 `5ba176f2…`. The
two other steps run the registered harness at `50e68f1d8`, which they do not exercise differently.

**The cells** ([`run-cuda-retry.sh`](run-cuda-retry.sh), part `retry`, under the exclusive timing lock):
- `r-t-phi3`: phi3-mini first token at 512, goinfer and llama.cpp, 6 requests an arm. Ollama's arm of that cell was valid,
  is graded, and is not re-run. phi3-mini's 3,900-token first-token cells were not run when the step stopped, are not
  among the four, and are not run here.
- `r-d-26b`: the 26B decode at 128 tokens, context 2,048, goinfer and llama.cpp, 3 runs an arm. Ollama's arm is kept.
- `r-t-26b`: the 26B first token at 512 (the calibrated prompt of the second amendment), goinfer, Ollama and llama.cpp in
  one session, 6 requests an arm, Ollama placing the model itself (`-ollama-num-gpu 0`, the third amendment).

**Photo server:** the script runs `podman stop immich_server immich_machine_learning` after the pins and before the fit
checks, and `podman start immich_server immich_machine_learning` on any exit. It refuses to stop the containers while an
`immich-go` import runs. Both commands and their times are written to the run log.

**Estimated wall:** about 30 minutes (two fit checks, the load settling after the stop, then the three steps from the
first run's step walls). Start about 17:32 PST, expected finish about 18:05 PST (18:15 at the latest if the load is slow
to settle after the photo server stops).

### Amendment, 2026-12-14 12:45 PST: the Apple M1 Pro machine (the Metal cells), before its first timed cell

Filled in before any timed cell on this machine; nothing below changes a band, a bar or a guard. **Only the `dense` part
is run from this amendment.** The `moe` part (the 26B and gpt-oss 20B) is held for the maintainer: the start check of
the void rule cannot pass on this machine for either model (item 5). Its cells are not run until a dated amendment
settles that.

**The machine.** A MacBook Pro, Apple M1 Pro (8 cores), 16 GB of unified memory, macOS 26.7.3 (25G342), on mains power;
every checkpoint on the internal SSD. Desktop apps stay open, so by day the 1-minute load sits at about 3 to 5 and other
work on the machine raises it further; the job runs at night (case (a)).

**What differs from the CUDA machine, and why.**
- **No page-cache drop before a step.** macOS has no unprivileged per-file eviction (`posix_fadvise` does not exist there;
  `purge` needs root). Each step instead waits for the 1-minute load to fall under 4.0, the harness's own void-at-start
  threshold (half of 8 cores), and each cell runs behind the harness's darwin instant idle gate, as every Mac peer run
  since 2026-10-02 has. The void rule is unchanged.
- **mlx-lm is a fourth engine** on every small-model cell, as the Cells table registers.
- **Memory is host only:** the peak physical footprint summed over each engine's process tree; unified memory has no
  separate device figure.
- **goinfer's gpt-oss 20B arm will not run here.** Maintainer decision of 2026-09: gpt-oss 20B is off-limits to goinfer on
  this Mac by any path, after a decode on it drove system swap to 22.6 GB of a 23.5 GB swap file. Its peers' cells are
  reported, not graded, when the `moe` part runs.
- **No mlx-lm arm on the 26B or gpt-oss 20B.** Their MLX 4-bit checkpoints are about 15 and 12 GB. The 26B's is over the
  Metal working set this machine recommends to a process (12,713 MB, as llama.cpp's log reads it), and gpt-oss's is at
  its edge; with the GGUFs, goinfer's bundle and system swap on the same disk there was not room for both. mlx-lm on
  these two is recorded as not attempted, for that reason, not as a load failure.

**1. Harness.** The registered harness at `50e68f1d8` (`repotool` sha256 `8cb76979…`) for every step, and PR #1747's at
`c63057654` (sha256 `04f52026…`) for the 26B and gpt-oss first-token steps, whose replies stream no text for a one-token
request (the CUDA machine's fourth amendment). Each built with go 1.27.2 from a clean detached worktree and run from it.

**2. Pins.**
- **goinfer:** the `v0.27.0` tag (`3e61316ee`) from a clean detached worktree; the Metal server built there with
  `CGO_ENABLED=0 go build ./cmd/serve` in `backend/metal` (go 1.27.2), sha256 `2c240c52…`. aikit v2.2.1.
- **Ollama v0.40.22:** the release's `ollama-darwin.tgz`, its published sha256 (`52d17a0e…`) checked, unpacked under
  `~/goinfer-bench/peers/`; the binary's sha256 `b8323008…`. Its own model store, made of APFS clones: the `q05`, `q15`
  and `p3m-local` tags from the 0.32.5 store, and the `m26q4km` and `g20` tags with the CUDA machine's manifests and
  small blobs and clones of the two GGUFs below. Every digest equals the CUDA machine's; the old store is untouched.
- **Ollama 0.32.5** (Homebrew, its default store) as `ollama_old`: the bridge arm only.
- **llama.cpp v1.1.1** (commit `1579b025`), built here: Release, `GGML_METAL=ON` with the library embedded, AppleClang 21,
  CMake 4.5.1, the `llama-server` target; sha256 `9c2c81eb…`; the options are in its `CMakeCache.txt`.
- **mlx-lm 0.32.2** with mlx 0.32.5, in its own venv (Python 3.13.12), the older install untouched;
  `mlx_lm.server` sha256 `7c9271ec…`. mlx-community checkpoints: Qwen2.5-Coder-0.5B-Instruct-4bit at `6b16732e` and
  Phi-3-mini-4k-instruct-4bit at `5b3819ed` (both new), and the Qwen2.5-Coder-1.5B-Instruct-4bit already on the machine.
- **Checkpoints,** all under `~/models` on the internal SSD (the script refuses an archive path): the 0.5B and 1.5B
  `Q4_K_M` GGUFs and Phi-3 mini's `q4` GGUF, the same files to every engine except mlx-lm, goinfer at `int4` (Phi-3 mini
  at `q4k`). For the held `moe` part: the 26B as goinfer's `int4` bundle (sha256 `b8ab035c…`) against the `Q4_K_M` GGUF
  (`f55fc9ef…`), both the CUDA machine's files; gpt-oss 20B as ggml-org's `MXFP4` GGUF (`27cd6c43…`).
- **Prompts for the held part:** the 26B's at 512 tokens is the CUDA machine's calibrated file (`4f07c0bf…`). gpt-oss had
  no 512-token prompt; `G20:512` was calibrated the same way, by the harness's own tool with the v0.27.0 CUDA server on
  the CUDA machine (goinfer does not load gpt-oss on this Mac), into a copy of the harness's prompt file: 514 tokens,
  every other entry equal to the harness's own, the file's sha256 `bcba0f30…`.

**3. Fit checks** (2026-12-14 11:49–11:50 and 12:16 PST, the server and the flags each load starts with):
- 0.5B and 1.5B at context 4,096: `metal-resident (int4)`, 2 KV slots each (4 asked for); Phi-3 mini (`q4k`):
  `metal-resident (q4k)`, 2 KV slots, 0.78 GiB left for a request's own prefill. The `dense` part checks the same three
  again with `-require-backend` for the first-token cells.
- The 26B at context 2,048 with `-moe-cache-experts -require-backend`: `metal-resident (int4)`, weights 13.56 GiB, 2 KV
  slots (0.87 GiB), 0.69 GiB left for a request's own prefill. It loaded by day with the desktop apps open.

**4. How the `dense` cells run** ([`run-mac.sh`](run-mac.sh), part `dense`, one night job under the exclusive timing
lock; the harness's defaults: 3 runs a decode cell, 6 requests a first-token cell, the zero swap bar,
`BENCH_SWAP_VOID_STOP=3`, and `BENCH_SWAP_KILL_MB=1024`): decode at 128 for 0.5B and Phi-3 mini; the same for 1.5B with
`ollama_old` as a fifth arm (the bridge); decode at 3,900 for all three; first token at 512 and 3,900 for all three.
Engines goinfer, Ollama, llama.cpp, mlx-lm. A fit refusal exits 75 before any cell, and the night queue retries the job.

**5. Smoke checks** (untimed, not graded; 2026-12-14):
- **The small models, 11:50–11:56 PST:** the 0.5B decode with goinfer (`metal-resident (int4)`), Ollama v0.40.22,
  llama.cpp v1.1.1, mlx-lm 0.32.2 and Ollama 0.32.5, and the 0.5B first token at 512 with the four engines: every arm
  loaded and answered, token gates `ok`, whole memory readings, no swap growth.
- **The 26B and gpt-oss, 12:16–12:37 PST: no cell started, for two reasons.**
  - **The 26B cannot pass the void rule's start check on this machine, at any hour.** A cell starts only when available
    memory is at least the model's fit need: goinfer's `fit:` banner once one has been read, else the checkpoint's file
    size, with no margin; both in MiB. For the 26B that is 16,017 MiB (the GGUF). goinfer's banner would give
    14,776 MiB (13.56 GiB of weights and 0.87 GiB of KV), but the harness reads a banner only once goinfer's server has
    started, which its first cell never does, so the need stays at the file size. The machine has 16,384 MiB in all and
    showed 7,855 to 11,624 MiB available over the ten minutes. goinfer pages the 26B's experts, so its own fit check
    passes; the start check counts the whole checkpoint. Changing the start check's need for this model is a guard
    threshold, which is the maintainer's.
  - **gpt-oss's need is 11,548 MiB (the GGUF),** inside what this machine showed available at its best moment
    (11,624 MiB) and more than it showed for most of those ten minutes. Its smoke cells voided on load instead: another
    job on the machine (a JavaScript test suite, not part of this run) held the 1-minute load at 25 to 73 throughout.

**6. Estimated wall:** the `dense` part, from the smoke's arm times (about 25 to 70 s an arm-run with server start, 4 or 5
arms a cell, 3 runs) and the CUDA machine's first-token step: about 120 minutes, under the 3-hour budget. Queued
not before 22:00 PST; expected to finish about 00:00 PST if it starts at 22:00.

### Amendment, 2026-12-14: the remaining cells (Apple M1 Pro, then x86 CPU) run `bench-peer-suite` at its defaults

Decided by the maintainer on 2026-12-14, before any remaining cell: the Apple M1 Pro cells, then the Ryzen 9 5900XT CPU
cells, run `go run ./cmd/repotool bench-peer-suite` (merged as `1faf53372`;
`cmd/repotool/bench_peer_suite.go:runBenchPeerSuite`) and are graded with `bench-peer-grade`, at the suite's defaults. The
reason: one server lifecycle a model and engine replaces a server start and model load for every cell, which shortens the
remaining machines' runs and needs no hand-built run plan. The bands, the 5% spread cap, the token and decode-path gates, 3
runs a decode cell, 6 requests a first-token cell and the quant-class refusal are unchanged. For the Apple M1 Pro this
replaces the harness and run plan of the amendment above (its items 1 and 4, `run-mac.sh` with `bench-peer` and
`bench-peer-prefill`); that amendment's pins, fit checks and its hold on the `moe` part stand.

Each registered setting this replaces, and what replaces it:
- **8 completions of 64 tokens a run** ("Inherited unchanged") → **4 completions** a run (`-ncomp 4`), still 64 tokens.
- **Three voids in a row stop the step** (the cell validity rule, inherited, and `BENCH_SWAP_VOID_STOP=3` in the CUDA
  amendments) → **continue on void** (`-continue-on-void`, default on): a voided session is recorded VOID with its reason
  and the run goes on to the next model and engine.
- **The load-average idle gate** (`BENCH_MAX_LOADAVG=1.0` and the settle under a 1-minute load of 0.8, the CUDA
  amendment's item 4) → **the instant idle gate** (`-idle-gate instant`): a cell starts when at most 10% of all CPUs are
  busy over a 3-second window and no other timed workload is using CPU, waiting up to 10 minutes. On macOS the harness
  already defaulted to this gate.
- **Voids on system-wide swap growth** (the inherited rule, kept by the maintainer on 2026-12-11; "the zero swap bar") →
  **per-process swap on Linux** (`-swap-scope process`): a session voids when the server's own `VmSwap` rose above 0, and
  system swap is recorded as context. On macOS the suite's default stays system-wide swap.
- **Ollama `num_gpu` 99 on a GPU first-token cell** (the third amendment) → **0** (`-ollama-num-gpu 0`): no `num_gpu` is
  sent on any GPU cell, so Ollama places the model itself. A CPU cell still sends `num_gpu` 0, as before.
- **A server start for every cell** (the harness behind "servers restarted between engines" started one for each phase and
  depth) → **one server lifecycle per (model, engine)**: a cold-start warm-up, the prompt-cache checks, the first-token
  depths, then the decode depths, in that order (and on the first model, a sampled decode phase that is not a registered
  cell), one engine after another. Engines are still restarted between each other, but they now alternate per model, not
  per cell.

**The CUDA rows and the new rows are not like-for-like.** The RTX 2070 SUPER rows under *Results* were read with the harness
and settings the CUDA amendments name; the remaining rows are read with the suite's. A comparison across machines in this
campaign is therefore across two protocols as well as two machines, and is not published as like-for-like. Re-running the
CUDA cells under the suite would remove that difference; it is not planned (the maintainer's call).

### Amendment, 2026-12-14 13:00 PST: the Mac's 26B and gpt-oss 20B cells are dropped

Maintainer decision, 2026-12-14: the 26B and gpt-oss 20B cells on the Apple M1 Pro are not run, and the void rule's start
check is not changed for them. That check cannot pass for the 26B on a 16 GB machine (the Mac amendment's item 5), and
gpt-oss 20B on this Mac would have had no goinfer arm to grade against. Both rows are published for this machine as not
run, with this reason. The Mac's section is the three small models alone, run as the amendment above says; nothing else
changes.

### Amendment, 2026-12-15: the Apple M1 Pro's instant idle gate cap is 20% of all CPUs

Maintainer decision, 2026-12-15: on the Apple M1 Pro the suite's instant idle gate
starts a cell when at most **20%** of all CPUs are busy over its 3-second window (`BENCH_MAX_BUSY=20` in `run-mac-suite.sh`),
not 10% as the suite amendment above has it. The reason: with its apps quit, this machine read 15-36% busy for the whole
10-minute wait and never passed 10%, so its dense cells could not start. Nothing else changes, and the harness default
(10%) and every other machine's cap stay as they were.

What it means for the numbers: the Mac's cells under this amendment run with up to a fifth of the CPUs busy in the
background, so they are not comparable with a run under the 10% cap, and are published with the cap they ran under.

The night of 2026-12-14 (`run-mac-suite.sh` at `caf479c2d`, started 22:01 PST): the dense step was refused by the gate
before any cell ("16.6% of all CPUs busy over 3 s (cap 10%) after waiting 601s"), so no dense cell exists from that night.
The bridge step then passed the 10% gate after about 7.7 minutes and ran its one cell: 1.5B decode at 128 tokens on Ollama
0.32.5, 85.1 tok/s greedy. That reading was taken under the 10% cap and is kept in the record as such; the job under this
amendment runs the bridge again in the same session as the dense cells, under the 20% cap, and that reading is the one
reported beside them.

One run started under the 20% cap before this amendment was committed: at the maintainer's word, the job ran as a day
test from `caf479c2d` with `BENCH_MAX_BUSY=20` set in its environment, passed the gate and started its dense cells at
06:09 PST on 2026-12-15. It ran by day with the owner at the machine, so its cells are labelled a test until graded. Every
other cell under this cap comes after this amendment.

The job script also now exits 75 (the night queue retries) when the gate refuses the dense step before any cell, instead of
going on to the bridge, and logs the busiest processes before the dense step and after a refusal, so a refusal names its
cause.

### Amendment, 2026-12-17: the Apple M1 Pro's Phi-3 mini cells, re-run on the memory guard of 2026-12-15

Written before the run. On 2026-12-15 the v0.27.0 Metal server refused Phi-3 mini on this machine at the suite's defaults
(2 KV slots x 4,096) through its swap guard's compressed-memory rule ("swap guard tripped: swap grew past the guard
threshold"), with system swap at 0. The maintainer recorded that refusal as the v0.27.0 result, and it stays so. The guard was
then rewritten (`docs/code-notes/guards.md`: kernel pressure and disk swap I/O rates instead of a process's compressed
pages), and the maintainer asked for the Phi-3 mini cells to be run again on it.

- **Cells:** Phi-3 mini only, all four engines, the suite's default depths, `run-mac-suite.sh` with `PHI3_NEWGUARD=1`, at
  night with the apps closed, under the 20% cap. No bridge step.
- **goinfer's arm is not v0.27.0:** the Metal server is built from the queued tree's HEAD (on `main` after this amendment),
  the same way as v0.27.0's (`CGO_ENABLED=0 go build ./cmd/serve` in `backend/metal`), and its sha256 goes in the provenance
  file. Its rows are reported as that build, beside the v0.27.0 refusal, not in place of it. The peers' pins are unchanged.
- **Fit check, 2026-12-17 07:05 PST** (a server built at `7c5f60928`, the flags the job uses, apps open): served, metal-resident
  q4k, 2 KV slots x 4,096 (3.02 GiB KV, weights 2.62 GiB, budget 4.90 GiB).
- **If goinfer refuses again**, that is the result: the record quotes the guard's own message from the server log.
- Nothing else changes: bands, void rule, idle gate, guard thresholds. Estimated wall about 30 minutes.

### Amendment, 2026-12-18: the peers' saved prompt KV on the Apple M1 Pro's Phi-3 mini cells, before the re-run

Written before the run. **Why Ollama and llama.cpp were VOID on 2026-12-17:** their own prompt caches. `llama-server`, which Ollama
also runs, copies a finished prompt's KV into host memory, up to 8,192 MiB by default. Phi-3 mini's KV is large (1,536 MiB for 4,096
positions), and the suite sends distinct 3,900-token prompts, so each one added 1,476 MiB.

- Ollama's log shows the cache at up to 8,162 of 8,192 MiB. Its footprint rose from 2,658 to 11,165 MiB in steps of about 1,476.
- llama.cpp's footprint rose the same way, to 11,355 MiB, and its log shows 1,476 MiB entries being dropped to make room.
- It was not left over from the session before. The day run of 2026-12-15 did the same: Ollama's session started at 0 MB of swap and
  grew 2,817 MB, llama.cpp's grew 1,751 MB, and both were VOID there too.
- It was not parallel slots: Ollama ran one slot, and llama.cpp's four share one 4,096-position KV (1,536 MiB).
- mlx-lm keeps ten prompts by default. Its cache stood at 8.26 GB when Metal ran out of memory.

goinfer also saves prompt KV in host memory, and limits it to a tenth of RAM (1,638 MiB here; its log: "1464 of 1638 MiB held"). So:

- **Every engine gets goinfer's limit for saved prompt KV, 1,638 MiB**, in `PHI3_NEWGUARD=1` mode: `LLAMA_ARG_CACHE_RAM=1638` for
  `llama-server` and for Ollama's, and `--prompt-cache-bytes` at 3,174 MiB for mlx-lm, which counts the running request's KV (1,536 MiB)
  in that figure. One full 3,900-token prompt still fits. The peers are otherwise at their defaults, and the provenance file records
  the limits. Checked by day with one untimed load each: both `llama-server` logs read "prompt cache is enabled, size limit: 1638 MiB",
  and mlx-lm's server starts with the flag. What the swap does over a whole session is not known until the run.
- **What it can change in the peers' numbers:** the first-token cells' prompts are distinct, so none of them reads a saved prompt
  under either limit. The decode cells repeat one prompt, which is still in the live slot, and their rate is timed after it. A
  save still happens before a new prompt, as before; what differs is how many are kept. These peer rows are labelled "prompt cache
  limited to 1,638 MiB".
- **Unchanged:** the void rule (system swap growth above 0), the cells, the order (mlx-lm last), the context (4,096 for every engine),
  the bands, the idle-gate cap and the binaries. If a peer's swap still grows, its cells are VOID again and that is the record.
- **goinfer runs again in the same session**, built from the queued tree's HEAD, because a ratio needs both sides from one session. No
  number from 2026-12-17 is paired with one from this run.

### Amendment, 2026-12-19: the Ryzen 9 5900XT machine (the x86 CPU cells), before its first timed cell

Written before any timed cell; nothing here changes a band, a bar or a guard. `run-x86.sh` is the job. It has not run: it needs clock
boost off, which only the maintainer switches. The script reads `/sys/devices/system/cpu/cpufreq/boost`, refuses to start unless it
is 0 (exit 78, nothing loaded), and never writes it. It also reads it every 5 seconds; one reading that is not 0 fails the job and voids every cell.

**Cells.** 0.5B, 1.5B and Phi-3 mini (`q4k`); first token at 512 and 3,900 tokens, decode at 128 and 3,900; goinfer, Ollama, llama.cpp.
Plus the bridge (1.5B decode at 128 on Ollama 0.32.5, reported, not graded). The table's 7B and gpt-oss 20B cells for this machine are not
in this job and stay owed.

**The machine.** AMD Ryzen 9 5900XT (16 cores, 32 threads), governor `powersave` (amd-pstate-epp), 64 GB of DDR4 at 2,133 MT/s, Linux
7.3.4. The published x86 rows were read on a Ryzen 7 3700X, and this
machine's own figures from before 2026-12-12 19:40 PST with the memory at 3,600 MT/s, so no figure here is set beside either.

**Pins.** The script checks the sha256 of every binary and checkpoint and stops on any other.

| what | version |
|---|---|
| goinfer | v0.27.0 (`3e61316ee`), aikit v2.2.1, `CGO_ENABLED=0`, the CPU server |
| Ollama | 0.40.24, the release archive (its digest matches the published one) |
| llama.cpp | v1.2.0 (`7b923e60a`), built here for the CPU only: `GGML_CUDA=OFF`, `GGML_NATIVE=ON`, OpenMP, GNU 16.2.1 |
| bridge | Ollama 0.32.5 |
| harness | `bench-peer-suite` at `362ed3afb` |

- **Newer peers than the other machines' rows.** The registration takes each peer's latest release on the day a machine runs. The
  CUDA and Metal rows used Ollama 0.40.22 and llama.cpp v1.1.1, so a peer's rows are not comparable across machines.
- **Checkpoints:** the two Qwen2.5-Coder `Q4_K_M` files and Phi-3 mini's `q4` file, from local NVMe, the same to every engine (goinfer at
  `int4`, Phi-3 mini at `q4k`). Ollama's stored copies hold the same metadata and tensors as those files: 291, 339 and 195 tensors
  compared, none different.

**How the cells run.** `bench-peer-suite` at its defaults (amendment of 2026-12-14), each engine at its default thread count, with three settings of this machine:

- **`-load-cap 8`.** The registered rule voids a cell that starts above half the cores, 8.0 here. The harness took half the logical CPUs,
  16 on this machine. The flag is new in `362ed3afb`; a start above the cap waits and is re-run in place.
- **The GPU is hidden with two variables,** `CUDA_VISIBLE_DEVICES=-1` and `GGML_VK_VISIBLE_DEVICES=-1`. With the first alone Ollama 0.40.24 still
  found the card through Vulkan. It placed nothing on it, because the harness also asks for zero GPU layers, and with both variables
  each Ollama reports the CPU only. The job fails if any Ollama log names another device.
- **The photo server on this machine is paused** for the job and resumed on any exit, as in the CUDA cells.

**Fit checks** (context 4,096, by day, untimed, on a busy machine with boost on; their speeds are not recorded). Every load was admitted and answered at 128
and 3,900 tokens (150 and 3,952 sent; Phi-3 mini 129 and 3,930), and no process swapped ([`x86-fit-checks/`](x86-fit-checks/)). Peak resident memory, one prompt of each depth:

| | goinfer's plan (weights + KV) | goinfer | Ollama | llama.cpp |
|---|---:|---:|---:|---:|
| 0.5B | 0.33 + 0.05 GiB | 605 MiB | 643 MiB | 679 MiB |
| 1.5B | 1.12 + 0.11 GiB | 1,547 MiB | 1,337 MiB | 1,937 MiB |
| Phi-3 mini | 2.29 + 1.50 GiB | 7,035 MiB | 5,515 MiB | 6,732 MiB |

goinfer's decode path reads `cpu` for all three. 62 GiB is installed, so no load is near its limit. The peers also save finished prompts'
KV in host memory, up to 8,192 MiB; that fits here, so the limit set on the M1 Pro for Phi-3 mini is not used.

**Phi-3 mini at 3,900 tokens: full attention on every engine.** The file omits the model's 2,047-token window. goinfer v0.27.0 therefore runs it
with full attention; `main` applies the window since #1939, and the registered build is not changed. The peers do the same: Ollama's log reads
`n_swa = 0`, and llama.cpp v1.2.0 sets no window without the metadata key. (A llama.cpp build of August 2024 did apply one by default; the two releases
used in this campaign do not.) Asked about a real text of 3,244 tokens, all three engines return a string of digits. So the speed
comparison is like for like and the cell stays, under these limits:

- its rows are labelled "full attention; the file omits the 2,047-token window, and replies break down at this length";
- none of them is set beside a figure from a goinfer build that applies the window.

**Wall time and stopping.** About 55 minutes, at most 75: 32 minutes of cells (from the December boost-off runs of the same models),
waits for the 1-minute load to fall under 8 between servers, the preflight and the bridge. A void cell is re-run in place and listed. The bands, bars and grader are the registration's.

### Second amendment, 2026-12-19 21:34 PST: the Ryzen 9 5900XT's 7B and gpt-oss 20B cells, before their first timed cell

The setup of this machine's amendment above, unchanged, for Qwen2.5 7B (`Q4_K_M`) and gpt-oss 20B (`MXFP4`): first token at 512, decode at 128, no bridge (`LARGE=1 run-x86.sh`). What differs:

- **Checkpoints:** sha256 `65b8fcd9…` (7B) and `27cd6c43…` (gpt-oss), from local NVMe; goinfer loads both from the `int4` `.giw` files it had already written beside them. Ollama's gpt-oss is the same file, and its 7B has the same metadata and 339 tensors.
- **Harness:** `0457a8df7` (#1953). System swap growth is recorded and no longer voids a cell, as the registration's never-swap rule says; the servers' own swap still does. Nothing else in the harness changed.
- **gpt-oss's 512-token prompt:** `G20:512` of the 2026-12-14 amendment (514 tokens, file sha256 `bcba0f30…`).
- **gpt-oss's first token is graded.** With a one-token reply all three servers report 514 prompt tokens and one hidden token, and the harness times each to the moment that token is counted.
- **Time:** about 40 minutes, from today's Phi-3 session and the December rates; the suite is stopped at 75. The job waits for boost to read 0 until 00:30 PST, then gives up.

Every load answered before the run, and none swapped: [`fit-checks-7b-gptoss.log`](x86-fit-checks/fit-checks-7b-gptoss.log) (its three `JSONDecodeError` lines are the probe's own, on keep-alive lines) and [`preflight-7b-gptoss.log`](x86-fit-checks/preflight-7b-gptoss.log).

## Results

### RTX 2070 SUPER (8 GB), CUDA, 2026-12-13 (driver 620.70.06, Ryzen 9 5900XT, memory at 2,133 MT/s, boost on)

Run from 12:20 to 13:26 PST under the exclusive timing lock, with the photo server's two containers paused for each part
and resumed after it. goinfer v0.27.0 (`3e61316ee`), Ollama v0.40.22, llama.cpp v1.1.1 (`1579b025`), Ollama 0.32.5 on the
bridge arm; pins and hashes as in the amendment above, every checkpoint read from local NVMe. Each decode and first-token cell
started with the 1-minute load under 1.0 (the harness's gate) and over 56 GB available; the long conversation's passes
started at 0.66 to 2.15 (its registered cap is 8.0) with over 58 GB available. Raw records, grader output and the run logs are in
[`results-cuda-2026-12-13/`](results-cuda-2026-12-13/); the servers' own logs are in its `serve-logs.tar.gz`. The outcome
column is the grader's (`repotool bench-peer-grade`), by the registered bands. Memory is each server's own: host is the
`VmHWM` summed over its process tree, device the peak of its `nvidia-smi` per-process figure; LOWER and HIGHER are
goinfer's against the peer.

**What stopped, and what was not run:**

- **An attempt before the counted run is not counted.** The dense part first started at 11:49 PST. Another job on the
  machine (a photo import, not part of this run) raised the load to about 17 a few minutes in, and the run was stopped by
  hand at 11:59 PST with six decode cells recorded. They are kept in `dense-attempt1/` and are not graded.
- **phi3-mini's first token: the 512-token llama.cpp arm is VOID** (three swap voids in a row, +38.8, +4.5 and +0.65 MB),
  which stops the step, so **phi3-mini's 3,900-token first-token cells were not run.**
- **The 26B decode against llama.cpp is VOID** (three swap voids in a row, +446, +32 and +12 MB). The goinfer and Ollama
  arms of that cell are valid and graded.
- **The 26B first token against llama.cpp is VOID** (three swap voids in a row, +2.0, +30.4 and +2.6 MB). **Against Ollama
  it is VOID** as well: the first run sent `num_gpu` 99 and Ollama could not load the model (third amendment). The re-run
  let Ollama place it and Ollama answered every request, but it ran the 26B through its bundled llama-server runner, whose
  replies carry none of the timing fields the harness reads, so every request failed the token gate. goinfer's arm of each
  run is valid: a median of 4,656 ms (first run) and 4,634 ms (re-run) to the first token of a 514-token prompt. For context
  only, not graded and not the same instrument: the peers' own server logs give 1,181–1,226 ms (Ollama) and
  1,292–1,355 ms (llama.cpp) of prompt evaluation for the same prompt.
- **Where the swap went.** Every swap void today was on a llama.cpp load except one goinfer pass of the long conversation
  (+160.7 MB). The system swap-out counter did not move across any valid decode cell; it moved in the voided cells and
  during the untimed fit checks that load the 26B and the 35B (7,418 to 7,588 MB). Swap here
  is zram first (8 GB, priority 100) with zswap on and swappiness 10; no cgroup limit applies; the largest swapped process
  was the paused photo server (926 MB). That says what was pushed out, not why the kernel pushed it with over 50 GB free.
  The zero-growth bar is the registered one and is unchanged.

**Decode, tokens a second** (three runs an arm; pairs are goinfer ÷ peer, run by run):

| model | depth | peer | goinfer tok/s | peer tok/s | pairs | outcome | host MiB goinfer / peer | device MiB goinfer / peer |
|---|---|---|---|---|---|---|---|---|
| 1.5B | 128 | ollama | 265.5 | 232.3 | 1.145, 1.141, 1.143 | AHEAD | 1332.9 / 1539.1 (LOWER) | 1610 / 1242 (HIGHER) |
| 1.5B | 128 | llamacpp | 265.5 | 228.7 | 1.161, 1.161, 1.159 | AHEAD | 1332.9 / 1493.8 (LOWER) | 1610 / 1242 (HIGHER) |
| 1.5B | 128 | ollama_old | 265.5 | 214.6 | 1.237, 1.237, 1.238 | REPORTED | 1332.9 / 1544.7 (LOWER) | 1610 / 1236 (HIGHER) |
| 0.5B | 3900 | ollama | 425.7 | 365.2 | 1.167, 1.165, 1.165 | AHEAD | 697.4 / 942.3 (LOWER) | 670 / 584 (HIGHER) |
| 0.5B | 3900 | llamacpp | 425.7 | 354.8 | 1.199, 1.201, 1.199 | AHEAD | 697.4 / 896.5 (LOWER) | 670 / 584 (HIGHER) |
| 1.5B | 3900 | ollama | 225.6 | 215.2 | 1.047, 1.048, 1.050 | AHEAD | 1441.2 / 1540.3 (LOWER) | 1812 / 1246 (HIGHER) |
| 1.5B | 3900 | llamacpp | 225.6 | 212.5 | 1.063, 1.061, 1.061 | AHEAD | 1441.2 / 1494.1 (LEVEL) | 1812 / 1246 (HIGHER) |
| 7B | 3900 | ollama | 73.0 | 75.0 | 0.974, 0.974, 0.975 | LEVEL | 4677.4 / 4938.1 (LOWER) | 5620 / 4670 (HIGHER) |
| 7B | 3900 | llamacpp | 73.0 | 74.4 | 0.982, 0.981, 0.982 | LEVEL | 4677.4 / 4895.8 (LEVEL) | 5620 / 4670 (HIGHER) |
| phi3-mini | 3900 | ollama | 73.9 | 72.4 | 1.022, 1.020, 1.020 | LEVEL | 4066.8 / 2706.5 (HIGHER) | 5872 / 3968 (HIGHER) |
| phi3-mini | 3900 | llamacpp | 73.9 | 69.9 | 1.057, 1.057, 1.058 | AHEAD | 4066.8 / 2659.4 (HIGHER) | 5872 / 3968 (HIGHER) |
| 0.5B | 128 | ollama | 540.9 | 385.4 | 1.398, 1.407, 1.406 | AHEAD | 668.5 / 942 (LOWER) | 670 / 582 (HIGHER) |
| 0.5B | 128 | llamacpp | 540.9 | 375.6 | 1.440, 1.439, 1.441 | AHEAD | 668.5 / 897.3 (LOWER) | 670 / 582 (HIGHER) |
| 7B | 128 | ollama | 82.5 | 78.8 | 1.047, 1.047, 1.048 | AHEAD | 4399.1 / 4939 (LOWER) | 5170 / 4664 (HIGHER) |
| 7B | 128 | llamacpp | 82.5 | 78.3 | 1.054, 1.054, 1.054 | AHEAD | 4399.1 / 4895.8 (LOWER) | 5170 / 4664 (HIGHER) |
| phi3-mini | 128 | ollama | 133.9 | 130.7 | 1.023, 1.024, 1.025 | LEVEL | 2547.6 / 2705.1 (LOWER) | 5580 / 3964 (HIGHER) |
| phi3-mini | 128 | llamacpp | 133.9 | 130.5 | 1.025, 1.025, 1.026 | LEVEL | 2547.6 / 2660.7 (LEVEL) | 5580 / 3964 (HIGHER) |

The bridge arm (1.5B at 128 tokens, Ollama 0.32.5) is reported, not graded: 214.6 tok/s against 232.3 for v0.40.22 in
the same session, so Ollama's own release moved this cell by about 8%. The 2026-11-20 rows were read on another CPU,
another driver and another memory speed, so no move from them is attributed here.

**The 26B decode, at 128 tokens, context 2,048:**

| model | depth | peer | goinfer tok/s | peer tok/s | pairs | outcome | host MiB goinfer / peer | device MiB goinfer / peer |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B | 128 | ollama | 45.9 | 29.2 | 1.570, 1.566, 1.577 | AHEAD | 26667 / 16888 (HIGHER) | 6576 / 5828 (HIGHER) |
| Gemma 4 26B-A4B | 128 | llamacpp | | | | VOID (three swap voids) | | |

**First token, milliseconds** (six requests an arm; the outcome reads the six pairs):

| model | prompt tokens | peer | goinfer ms (median) | peer ms (median) | median pair | outcome | host MiB goinfer / peer | device MiB goinfer / peer |
|---|---|---|---|---|---|---|---|---|
| 0.5B | 512 | ollama | 35.8 | 31.9 | 0.886 | AMBIGUOUS-LOW | 669.5 / 940.6 (LOWER) | 670 / 592 (HIGHER) |
| 0.5B | 512 | llamacpp | 35.8 | 34.9 | 0.975 | AMBIGUOUS-LOW | 669.5 / 897.3 (LOWER) | 670 / 592 (HIGHER) |
| 0.5B | 3900 | ollama | 289.9 | 240.1 | 0.829 | BEHIND | 1150.5 / 1212.3 (LEVEL) | 784 / 586 (HIGHER) |
| 0.5B | 3900 | llamacpp | 289.9 | 237.2 | 0.819 | BEHIND | 1150.5 / 1159.7 (LEVEL) | 784 / 586 (HIGHER) |
| 1.5B | 512 | ollama | 89.8 | 68.7 | 0.769 | AMBIGUOUS-LOW | 1334.3 / 1540.7 (LOWER) | 1672 / 1254 (HIGHER) |
| 1.5B | 512 | llamacpp | 89.8 | 73.0 | 0.815 | BEHIND | 1334.3 / 1493.2 (LOWER) | 1672 / 1254 (HIGHER) |
| 1.5B | 3900 | ollama | 652.4 | 564.8 | 0.866 | BEHIND | 2474.3 / 1848.9 (HIGHER) | 1820 / 1246 (HIGHER) |
| 1.5B | 3900 | llamacpp | 652.4 | 550.1 | 0.843 | BEHIND | 2474.3 / 1796.5 (HIGHER) | 1820 / 1246 (HIGHER) |
| 7B | 512 | ollama | 407.1 | 247.0 | 0.607 | AMBIGUOUS-LOW | 4426.9 / 4937.5 (LOWER) | 5294 / 4678 (HIGHER) |
| 7B | 512 | llamacpp | 407.1 | 266.5 | 0.653 | BEHIND | 4426.9 / 4895.9 (LOWER) | 5294 / 4678 (HIGHER) |
| 7B | 3900 | ollama | 2939.9 | 2020.2 | 0.687 | BEHIND | 6865.3 / 4940.3 (HIGHER) | 5620 / 4670 (HIGHER) |
| 7B | 3900 | llamacpp | 2939.9 | 1982.2 | 0.675 | BEHIND | 6865.3 / 4895.6 (HIGHER) | 5620 / 4670 (HIGHER) |
| phi3-mini | 512 | ollama | 1250.5 | 195.7 | 0.156 | BEHIND | 2548.6 / 2709.2 (LOWER) | 5668 / 3974 (HIGHER) |
| phi3-mini | 512 | llamacpp | | | | VOID (llamacpp: no arm recorded) | | |
| phi3-mini | 3900 | both | | | | not run (the step stopped) | | |
| Gemma 4 26B-A4B | 512 | ollama | 4634 | | | VOID (no timings from Ollama's runner) | | |
| Gemma 4 26B-A4B | 512 | llamacpp | 4656 | | | VOID (three swap voids) | | |

phi3-mini's first token at 512 tokens is the largest gap read here: 1,251 ms against Ollama's 196. Its prefill ran the
batched CUDA path (the serve log's `prefill path: batched`), so it is that path's speed on this `q4k` checkpoint, not a
fallback.

**The long conversation, Qwen3.6-35B-A3B** (goinfer A1 B1 B2 A2; seconds a request; r is llama.cpp ÷ goinfer, so above 1 is
goinfer faster; graded by `grade_lc.py`):

| request | goinfer s (A1, A2) | llama.cpp s (B1, B2) | pairs | outcome |
|---|---|---|---|---|
| r1, cold 16,375-token prompt, 1 token | 49.18, 49.13 | 53.53, 53.55 | 1.088, 1.090 | AHEAD |
| r2, 8,178 tokens added, 1 token | 33.35, 33.35 | 27.80, 27.80 | 0.833, 0.833 | BEHIND |
| r3, 2,070 tokens added, 1 token | 9.90, 9.90 | 7.20, 7.20 | 0.727, 0.727 | BEHIND |
| r4, the same prompt again, 64 tokens | 2.775, 2.775 | 1.891, 1.873 | 0.681, 0.675 | BEHIND |

- Peak memory: goinfer 36,529 / 36,549 MiB host and 6,666 MiB device; llama.cpp 21,176 MiB host and 5,858 MiB device. Neither
  server's own `VmSwap` rose above 0.
- Valid passes: B1 voided once (+13.6 MB) and A2 once (+160.7 MB); each re-run in place was valid.
- goinfer's expert cache held 48 slots a layer in every pass (free VRAM at load), and all four of goinfer's replies equal
  the reference texts in both passes and in the voided attempt. The smoke pass's differing r4, at 52 slots, did not recur.
- llama.cpp counts each prompt one token shorter, returns an empty text for r1's one token and stops r4 at 60 tokens, as
  in the smoke checks. r4 is graded on seconds a request as registered, so llama.cpp's figure covers 60 tokens against
  goinfer's 64.

Under the decision rule, the BEHIND first-token rows and the three BEHIND long-conversation requests become ranked rows in
the speed work's ledger. Publishing to `docs/benchmarks.md` and the website waits for the other machines' sections.

**Still owed on 2026-12-13:** the x86 CPU cells and the Apple M1 Pro cells; both are read below.

### RTX 2070 SUPER, CUDA: the retry of the four VOID cells, 2026-12-13 17:29–17:43 PST

Run as the fourth amendment registered it (`run-cuda-retry.sh retry`, under the exclusive timing lock), with the machine,
pins and conditions of the section above. The 26B first-token step ran the harness built from PR #1747 at `c63057654`
(merged as `abfa76b14`). The other two steps ran the registered harness at `50e68f1d8`. Raw records, the grader's output,
the run log, the fit logs and the servers' logs are in [`results-cuda-2026-12-13/retry/`](results-cuda-2026-12-13/retry/).
The peers' raw one-token streams behind the fix are in its `hidden-first-token-streams.txt`.

**The photo server:** `podman stop immich_server immich_machine_learning` at 17:29:07 PST, before the fit checks (no
`immich-go` import was running), and `podman start immich_server immich_machine_learning` at 17:43:41 PST, as the script
exited. Both containers were up again a second later.

**Each cell started** with the 1-minute load at 0.64 to 0.93 and between 60,550 and 60,634 MiB available. System swap was
1,335 MiB when the first step started and 1,615 MiB when the run ended. Every swap void was on a llama.cpp load of the 26B
GGUF for the first-token cell. The photo server was stopped for the whole run.

| cell | peer | goinfer | peer | pairs | outcome | host MiB goinfer / peer | device MiB goinfer / peer |
|---|---|---|---|---|---|---|---|
| phi3-mini first token, 512 tokens (ms, median) | llamacpp | 1,246.8 | 196.6 | 0.157 to 0.158 (six) | BEHIND | 2549 / 2662.5 (LEVEL) | 5668 / 3976 (HIGHER) |
| Gemma 4 26B-A4B decode, 128 tokens (tok/s) | llamacpp | 45.9 | 28.9 | 1.586, 1.577, 1.585 | AHEAD | 26639.1 / 16866.6 (HIGHER) | 6578 / 5930 (HIGHER) |
| Gemma 4 26B-A4B first token, 514-token prompt (ms, median) | ollama | 4,629.6 | 1,217.4 | 0.263 to 0.265 (six) | BEHIND | 26655.3 / 19184.4 (HIGHER) | 6672 / 5850 (HIGHER) |
| Gemma 4 26B-A4B first token, 514-token prompt | llamacpp | | | | VOID (three swap voids, +146.9, +87.4 and +47.0 MB) | | |

- **Each valid cell was valid on its first attempt,** with both token gates `ok` and each server's own `VmSwap` at 0.
- **The 26B first token against llama.cpp is VOID for the second time.** The rule stopped the step after three swap voids
  in a row. It is not retried again without the maintainer. Its goinfer and Ollama arms ran first in the same session, as
  the harness orders them, and that pair is graded above.
- **Ollama's first token on the 26B was read from its count of generated tokens on all six requests**
  (`first_token_by_count` 6). Its stream carries no text for the one token asked for, as the fourth amendment says.
  goinfer's six requests all streamed text (`first_token_by_count` 0).
- **The pinned-harness cells are unchanged in instrument.** The phi3-mini and 26B decode cells ran `50e68f1d8`. The fix is
  in the first-token mode only, and it changes nothing for a request whose first token streams text.
- goinfer's 26B expert cache held 37 slots a layer in both 26B cells, which is what its served cells held in the first
  run (`moe/serve-logs` there). goinfer's 26B first token, 4,629.6 ms, matches the first run's 4,656 and 4,634 ms.
  phi3-mini's, 1,246.8 ms, matches its 1,250.5. Ollama's 1,217.4 ms falls inside the 1,181–1,226 ms that its server log
  gave in the first run for prompt evaluation alone.
- Ollama's host peak rose request by request, from 18,100.6 to 19,184.4 MiB over the six. The figure in the table is the
  peak, as registered.
- **Not run:** phi3-mini's first token at 3,900 tokens. The first run's stop left it unrun. It is not among the four cells
  and is still owed.

Under the decision rule, the two new BEHIND first-token rows (phi3-mini against llama.cpp, the 26B against Ollama) become
ranked rows in the speed work's ledger.

### Apple M1 Pro (16 GB), Metal: 0.5B and 1.5B at v0.27.0, 2026-12-15 06:59–07:14 PST

**Against mlx-lm, goinfer is behind on the 1.5B at 3,900 tokens, on both decode (0.880) and first token (0.918), the only two cells of eight graded without
an ambiguity.** Every pair of the 1.5B's decode at 128 (0.826 to 0.898) is also under 0.97, but mlx-lm's spread is over the cap, so that cell claims nothing. No cell is
AHEAD of mlx-lm. **Against Ollama and llama.cpp, goinfer is ahead in 11 of the 12 cells outside the 512-token first token, and level in the other** (0.5B decode at
3,900 against Ollama). The first token at 512 is AMBIGUOUS against every engine, because goinfer's own spread
(12.8% and 11.8%) is over the 5% cap; mlx-lm's is too.

**This record was written on 2026-12-19, four days after the run. The figures had been seen before it was written.** The run was made under the amendments of
2026-12-14 and 2026-12-15.

Two runs were made that morning. **Run 2 is the graded one; run 1, the day test of 06:09 PST, is beside it below.** goinfer v0.27.0 (`3e61316ee`, the registered Metal
server, sha256 `2c240c52…`), Ollama 0.40.22, llama.cpp v1.1.1 (`1579b025`), mlx-lm 0.32.2 with mlx 0.32.5, Ollama 0.32.5 on the bridge arm, on macOS 26.7.3, every
checkpoint on the internal SSD. Raw records, the grader's output and the logs are in [`results-mac-2026-12-15/`](results-mac-2026-12-15/).

**Conditions of run 2:**

- **The idle gate's cap was 20% of all CPUs, not the suite's 10%, so these rows are not comparable with a run under the 10% cap.** The gate read 2.3% busy before goinfer's
  0.5B session and 9.5 to 15.2% before the other seven; six of the eight were over 10%.
- By day, minutes after a reboot (06:51 PST), on AC power. The job waited for the 1-minute load to fall from 114 to 2.6 first; the eight sessions started at 1.7 to 2.3. The 5-minute
  load was still 8.9 to 24.9 from the reboot. At least one desktop application was open. No thermal warning was recorded.
- System swap was 0 before and after each of the eight sessions, with no growth, no swap-in and no swap-out.
- Harness: `bench-peer-suite` at `abdc5eebe`, its defaults otherwise: one server an engine and model, 3 runs of 4 completions a decode cell, 6 requests a first-token
  cell. The engines ran one after another, not interleaved, so a pair is the two engines' runs of the same number.
- The server binary records go 1.27.5 and aikit v2.2.1. The amendment of 2026-12-14 says go 1.27.2; the sha256 is the one it registered. The log's `aikit v2.2.3` is the harness tree's.

**What is void in run 2: every Phi-3 mini cell,** and nothing on the 0.5B or 1.5B. goinfer's memory guard refused Phi-3 mini after one request, with system swap at 0; system swap grew
2,816.6 MB in Ollama's session and 1,750.6 MB in llama.cpp's; mlx-lm ran out of Metal memory at 3,900 tokens. The refusal stays the v0.27.0 result; the causes and the later runs,
which are not of v0.27.0, are in the amendments of 2026-12-17 and 2026-12-18 and the two sections below.

**Decode, tokens a second** (medians of three runs an arm; pairs are goinfer ÷ peer):

| model | depth | peer | goinfer tok/s | peer tok/s | pairs | outcome | host MiB goinfer / peer |
|---|---|---|---|---|---|---|---|
| 0.5B | 128 | Ollama | 200.3 | 159.5 | 1.256, 1.227, 1.274 | AHEAD | 237 / 558 (LEVEL) |
| 0.5B | 128 | llama.cpp | 200.3 | 148.9 | 1.346, 1.314, 1.366 | AHEAD | 237 / 547 (LEVEL) |
| 0.5B | 128 | mlx-lm | 200.3 | 134.8 | 1.149, 1.452, 1.538 | AMBIGUOUS-HIGH (capped) | 237 / 1,812 (LOWER) |
| 0.5B (sampled) | 128 | Ollama | 169.8 | 159.7 | 1.064, 1.047, 1.064 | AHEAD | 237 / 558 (LEVEL) |
| 0.5B (sampled) | 128 | llama.cpp | 169.8 | 149.5 | 1.151, 1.118, 1.135 | AHEAD | 237 / 547 (LEVEL) |
| 0.5B (sampled) | 128 | mlx-lm | 169.8 | 124.2 | 1.253, 1.419, 1.367 | AMBIGUOUS-HIGH (capped) | 237 / 1,812 (LOWER) |
| 0.5B | 3,900 | Ollama | 146.3 | 145.0 | 1.000, 1.009, 1.022 | LEVEL | 237 / 558 (LEVEL) |
| 0.5B | 3,900 | llama.cpp | 146.3 | 129.2 | 1.124, 1.127, 1.172 | AHEAD | 237 / 547 (LEVEL) |
| 0.5B | 3,900 | mlx-lm | 146.3 | 116.6 | 1.246, 0.934, 1.316 | AMBIGUOUS-LOW (capped) | 237 / 1,812 (LOWER) |
| 1.5B | 128 | Ollama | 97.5 | 90.3 | 1.081, 1.075, 1.079 | AHEAD | 417 / 985 (LEVEL) |
| 1.5B | 128 | llama.cpp | 97.5 | 84.0 | 1.164, 1.156, 1.160 | AHEAD | 417 / 976 (LEVEL) |
| 1.5B | 128 | mlx-lm | 97.5 | 110.5 | 0.884, 0.898, 0.826 | AMBIGUOUS-LOW (capped) | 417 / 2,797 (LOWER) |
| 1.5B | 3,900 | Ollama | 83.6 | 80.8 | 1.033, 1.037, 1.034 | AHEAD | 417 / 985 (LEVEL) |
| 1.5B | 3,900 | llama.cpp | 83.6 | 65.2 | 1.281, 1.285, 1.282 | AHEAD | 417 / 976 (LEVEL) |
| 1.5B | 3,900 | mlx-lm | 83.6 | 94.9 | 0.880, 0.883, 0.867 | BEHIND | 417 / 2,797 (LOWER) |

**First token, milliseconds** (medians of six requests an arm; pairs are peer ÷ goinfer):

| model | prompt tokens | peer | goinfer ms | peer ms | median pair (range) | outcome | host MiB goinfer / peer |
|---|---|---|---|---|---|---|---|
| 0.5B | 512 | Ollama | 130 | 147 | 1.132 (1.013 to 1.140) | AMBIGUOUS-HIGH (capped) | 237 / 558 (LEVEL) |
| 0.5B | 512 | llama.cpp | 130 | 165 | 1.273 (1.127 to 1.282) | AMBIGUOUS-HIGH (capped) | 237 / 547 (LEVEL) |
| 0.5B | 512 | mlx-lm | 130 | 136 | 1.049 (0.929 to 1.063) | AMBIGUOUS-LOW (capped) | 237 / 1,812 (LOWER) |
| 0.5B | 3,900 | Ollama | 1,139 | 1,404 | 1.233 (1.230 to 1.245) | AHEAD | 237 / 558 (LEVEL) |
| 0.5B | 3,900 | llama.cpp | 1,139 | 1,427 | 1.252 (1.251 to 1.254) | AHEAD | 237 / 547 (LEVEL) |
| 0.5B | 3,900 | mlx-lm | 1,139 | 1,083 | 0.950 (0.927 to 0.971) | AMBIGUOUS-LOW | 237 / 1,812 (LOWER) |
| 1.5B | 512 | Ollama | 431 | 457 | 1.060 (0.950 to 1.065) | AMBIGUOUS-LOW (capped) | 417 / 985 (LEVEL) |
| 1.5B | 512 | llama.cpp | 431 | 501 | 1.163 (1.040 to 1.170) | AMBIGUOUS-HIGH (capped) | 417 / 976 (LEVEL) |
| 1.5B | 512 | mlx-lm | 431 | 429 | 0.994 (0.888 to 1.001) | AMBIGUOUS-LOW (capped) | 417 / 2,797 (LOWER) |
| 1.5B | 3,900 | Ollama | 3,708 | 4,050 | 1.094 (1.085 to 1.102) | AHEAD | 417 / 985 (LEVEL) |
| 1.5B | 3,900 | llama.cpp | 3,708 | 4,121 | 1.111 (1.104 to 1.117) | AHEAD | 417 / 976 (LEVEL) |
| 1.5B | 3,900 | mlx-lm | 3,708 | 3,406 | 0.918 (0.910 to 0.927) | BEHIND | 417 / 2,797 (LOWER) |

- "Capped" means a run-to-run spread over the registered 5%, which makes a cell AMBIGUOUS whatever its pairs say. Sampled is temperature 0.8, top-k 40, top-p 0.9; it is not a registered cell.
- The prompts sent were 541 and 3,959 tokens (mlx-lm's 1.5B: 531 and 3,949).
- **The 1.5B decode at 3,900 against Ollama is AHEAD by little:** its lowest pair is 1.033 against a bar of 1.03.
- **Memory** is the peak physical footprint over the whole session, both depths together. LEVEL is the registered label, not a finding that the engines use the same memory: it compares
  footprints request by request, and needs all of them over 5% apart in one direction. Ollama and llama.cpp start the session at or below goinfer's
  figure (on the 1.5B goinfer is 1.34 and 1.42 times them at the first request) and end at 2.3 to 2.4 times it.

**goinfer's spread at 512 tokens is two slow requests, not one.** In both models the first two of the six are slow and the other four agree:

| 512 tokens, ms, in order | run 2 | run 1 |
|---|---|---|
| 0.5B | 146.1, 145.4, 129.4, 128.9, 129.9, 129.4 | 147.0, 145.7, 129.9, 129.1, 130.2, 129.0 |
| 1.5B | 481.3, 481.6, 432.5, 429.9, 428.8, 429.7 | 486.7, 484.1, 431.0, 432.0, 431.2, 431.0 |

The first two are about 12 to 13% slower than the rest, in both runs. At 3,900 tokens there is no such step. In the peers, Ollama's and mlx-lm's first request alone is slower, and llama.cpp's is not.
Why is not known: nothing here tests it. The grade uses all six, as registered.

**mlx-lm's 0.5B decode is unsteady:** 174.4, 134.8, 132.3 tok/s at 128 and 116.6, 156.6, 112.5 at 3,900 (spreads of 28.6% and 34.3%). The medians in the table hide that.

**The bridge** (1.5B decode at 128, reported, not graded): Ollama 0.32.5 read 84.6 tok/s beside 90.3 for 0.40.22 in the same job, so Ollama's releases moved this cell by about 7%. Run 1 read
85.2 beside 89.5, and the night of 2026-12-14 read 85.1 under the 10% cap.

**Run 1 against run 2.** Why run 2 is the graded run:

- The amendment of 2026-12-15 labels run 1's cells "a test until graded", and says every other cell comes after it. It was committed at 06:10 PST, in run 1's first minute, before run 1 had a result, and was on `main` before run 2 started.
- **Run 1's 0.5B goinfer session (06:09:29 to 06:10:09 PST) overlapped a build on the same machine and is void under the heavy-load rule,** which voids every 0.5B ratio of run 1. This rests on a working note
  made at the time: the harness did not mark the session, and nothing in the raw files shows the build.

Two things count against that choice and are stated here. Run 1 had been graded and its figures seen before run 2 started. And the decision rule re-runs only void cells, while run 2 repeated the whole step,
including the 1.5B sessions, which carry no void mark in run 1. Median pairs, run 2 / run 1, with the outcomes where they differ:

| model | cell | tokens | Ollama | llama.cpp | mlx-lm |
|---|---|---|---|---|---|
| 0.5B (run 1 void) | decode | 128 | 1.256 / 1.272 | 1.346 / 1.359 | 1.452 / 1.342 |
| 0.5B (run 1 void) | decode, sampled | 128 | 1.064 / 1.071 | 1.135 / 1.151 | 1.367 / 1.357 |
| 0.5B (run 1 void) | decode | 3,900 | 1.009 / 1.013 (LEVEL / AMBIGUOUS-HIGH) | 1.127 / 1.131 | 1.246 / 1.069 (AMBIGUOUS-LOW / AHEAD) |
| 0.5B (run 1 void) | first token | 512 | 1.132 / 1.133 | 1.273 / 1.260 | 1.049 / 1.048 |
| 0.5B (run 1 void) | first token | 3,900 | 1.233 / 1.228 | 1.252 / 1.241 | 0.950 / 0.964 |
| 1.5B | decode | 128 | 1.079 / 1.093 | 1.160 / 1.166 | 0.884 / 0.887 |
| 1.5B | decode | 3,900 | 1.034 / 1.032 | 1.282 / 1.280 | 0.880 / 0.864 |
| 1.5B | first token | 512 | 1.060 / 1.059 | 1.163 / 1.175 | 0.994 / 0.992 |
| 1.5B | first token | 3,900 | 1.094 / 1.082 | 1.111 / 1.120 | 0.918 / 0.912 |

**The outcomes differ in two cells, both on the 0.5B at 3,900 tokens, where run 1 is void:** decode against Ollama (LEVEL in run 2, AMBIGUOUS-HIGH in run 1) and decode against mlx-lm (AMBIGUOUS-LOW in run 2, AHEAD in run 1).
Every 1.5B outcome is the same in both. Run 1 ran before the reboot, with 642 MB of swap already in use and no growth in these eight sessions; its servers, peers and cap were the same.

**What is not shown:**

- No claim on the first token at 512 tokens, on the 1.5B's decode at 128 against mlx-lm, or on any 0.5B cell against mlx-lm.
- Nothing under the 10% idle cap, and nothing about what the background work up to the 20% cap cost each engine. goinfer's 0.5B session started on a quieter machine than its peers' did.
- No cause for the two slow first requests, for mlx-lm's spread, or for the memory differences.
- No Phi-3 mini ratio at v0.27.0. The 26B and gpt-oss 20B were not run on this machine (the amendment of 2026-12-14 13:00 PST).
- Not like-for-like with the RTX 2070 SUPER rows, which used another harness protocol.

**Files.** [`run2/`](results-mac-2026-12-15/run2/) and [`run1-test/`](results-mac-2026-12-15/run1-test/) each hold `dense/` and `bridge/` (the suite's records), `grade.txt` (`bench-peer-grade` over `dense/`), `run.log`, `logs/` (the
step logs, the provenance and the fit checks) and `serve-logs.tar.gz`. Home paths and the host name are replaced, and the lists of running applications and processes are left out of the logs. The grader at `abdc5eebe` and the current one print the same output.

### Apple M1 Pro (16 GB), Metal: Phi-3 mini on the memory guard of 2026-12-15, 2026-12-17 22:29–22:42 PST

Run under the amendment of 2026-12-17, as the night queue's job under the exclusive timing lock, on AC power with no desktop
application open, under the 20% idle-gate cap (every session started at 1.0 to 3.6% busy). goinfer's Metal server was built at
`795d46dff` (`serve-metal`, sha256 `df4ea5a8…`, go1.27.2), not v0.27.0: these goinfer rows are that build's, beside the v0.27.0
refusal of 2026-12-15, which stays the v0.27.0 result. The peers' pins are the Mac amendment's. Phi-3 mini's `q4` GGUF from
`~/models` on the internal SSD for goinfer (`q4k`), Ollama and llama.cpp; mlx-community's 4-bit checkpoint for mlx-lm. The fit check
before the first session: `metal-resident (q4k)`, 2 KV slots x 4,096 (3.02 GiB KV, weights 2.62 GiB, budget 6.44 GiB). The void rule is
the suite's macOS default, system-wide swap growth above 0. Raw records, grader output, the job's log and the servers' own logs are in
[`results-mac-2026-12-17-phi3-newguard/`](results-mac-2026-12-17-phi3-newguard/); the outcome is the grader's (`repotool
bench-peer-grade`).

**goinfer served every request: the guard did not trip, and system swap did not grow during its session** (328 MiB before and after,
swap-in and swap-out deltas 0). Its server log has no guard line beyond the arming and baseline lines.

| goinfer, built at `795d46dff` | reading | runs |
|---|---:|---|
| first token, 512 tokens (520 sent), ms, median | 1,891.2 | six, 1,890.3 to 1,903.3 |
| first token, 3,900 tokens (3,937 sent), ms, median | 24,391 | six, 24,127.6 to 24,607.5 |
| decode at 128, greedy, tok/s | 39.4 | 39.4, 39.6, 39.2 |
| decode at 3,900, greedy, tok/s | 27.8 | 27.9, 27.8, 27.7 |
| decode at 128, sampled (temperature 0.8, top-k 40, top-p 0.9), tok/s; not a registered cell | 38.5 | 38.6, 38.5, 38.5 |
| peak host footprint, MiB | 7,571.9 | |

**Ollama and llama.cpp: every cell is VOID** on the swap rule. System swap grew 3,041.4 MB during Ollama's session and 2,693.8 MB
during llama.cpp's (swap-outs 3,763.9 and 3,073.7 MB). Their readings are in the raw records; no ratio is quoted from them.

**mlx-lm: its session did not complete; Metal ran out of memory.** Its server log holds 21 tracebacks ending
`[METAL] Command buffer execution failed: Insufficient Memory`, while its prompt cache reached 8.26 GB in 10 sequences and its peak
footprint reached 12,772 MiB. System swap did not grow in its session. What the grader made of each cell:

| mlx-lm cell | what was recorded | grader's outcome |
|---|---|---|
| decode at 3,900, greedy | no completions | VOID (no runs recorded) |
| first token, 3,900 tokens | 2 of 6 requests gave no first token | VOID (token gate) |
| decode at 128, greedy | 2 runs of the registered 3, 7 completions, the shortest 57 of 64 tokens (gate `short`) | BEHIND, 0.601 and 0.603 |
| first token, 512 tokens | six requests; mlx-lm's spread 6.4%, over the 5% cap | AMBIGUOUS-LOW (capped), 0.585 to 0.627 |
| decode at 128, sampled (not a registered cell) | 22 completions, gate `ok` | BEHIND, 0.614 to 0.616 |

The decode-at-128 BEHIND rests on two runs where three are registered, from a session that later failed on memory. It is recorded
here as the grader printed it and is not carried to `docs/benchmarks.md` from this record without that caveat. Memory against mlx-lm
reads LOWER (goinfer 7,571.9 MiB, mlx-lm 12,772).

**What is not shown.** No ratio against Ollama or llama.cpp on this build. Nothing about why the peers' sessions grew swap by about
3 GB while goinfer's and mlx-lm's grew none; the record holds each session's swap readings and nothing on whose pages moved.

**Files.** `decode.json`, `prefill.json` and `suite-summary.json` (the suite's records), `grade.txt` (`bench-peer-grade` over them),
`run.log` (the job's output; the night runner's two header lines naming who queued the job are left out) and `serve-logs.tar.gz`
(the four servers' logs). The home-directory prefix is shortened to `~` in them; nothing else is changed.

### Apple M1 Pro (16 GB), Metal: Phi-3 mini with the peers' saved prompt KV limited, 2026-12-18 07:38–07:53 PST

Run under the amendments of 2026-12-17 and 2026-12-18, by day at the maintainer's word with the desktop applications closed, through the
night queue's runner under the exclusive timing lock, on AC power, under the 20% idle-gate cap. goinfer's Metal server was built at
`eea78d101` (`serve-metal`, sha256 `9fe9bc38…`, go1.27.2), not v0.27.0; the v0.27.0 refusal of 2026-12-15 stays the v0.27.0 result. The
peers' pins are the Mac amendment's, except that mlx-lm's server script carries the added flag (sha256 `f06b7637…`). Same checkpoints as
the section above. The fit check: `metal-resident (q4k)`, 2 KV slots x 4,096 (3.02 GiB KV, weights 2.62 GiB, budget 7.42 GiB). Raw
records, grader output and logs are in [`results-mac-2026-12-18-phi3-cachecap/`](results-mac-2026-12-18-phi3-cachecap/).

**goinfer is behind Ollama and llama.cpp in every pair of every cell.** Six registered cells against them grade BEHIND. The other two,
first token at 3,900 tokens, grade AMBIGUOUS-LOW on goinfer's own spread, though there goinfer takes about twice as long.

**The swap rule voided nothing.** System swap did not grow in any of the four sessions (970.75 MiB before the first, 954.75 after the
last, swap-outs 0), so the Ollama and llama.cpp cells, VOID on 2026-12-17, are valid here. goinfer's guard did not trip.

Readings are medians; a ratio is the median pair, goinfer ÷ peer for decode and peer ÷ goinfer for first token, so under 1 is behind.
**Both peers' rows: prompt cache limited to 1,638 MiB.**

| cell | goinfer | Ollama 0.40.22 | ratio (pairs) | outcome | llama.cpp v1.1.1 | ratio (pairs) | outcome |
|---|---:|---:|---|---|---:|---|---|
| first token, 512 tokens, ms | 1,866 | 1,307 | 0.700 (0.695 to 0.709) | BEHIND | 1,330 | 0.713 (0.708 to 0.714) | BEHIND |
| first token, 3,900 tokens, ms | 24,726 | 11,341 | 0.460 (0.453 to 0.483) | AMBIGUOUS-LOW (capped) | 11,667 | 0.474 (0.467 to 0.497) | AMBIGUOUS-LOW (capped) |
| decode at 128, greedy, tok/s | 38.1 | 42.9 | 0.890 (0.889 to 0.891) | BEHIND | 42.9 | 0.890 (0.890 to 0.891) | BEHIND |
| decode at 3,900, greedy, tok/s | 27.2 | 31.7 | 0.859 (0.854 to 0.859) | BEHIND | 31.5 | 0.865 (0.861 to 0.867) | BEHIND |
| decode at 128, sampled (0.8 / 40 / 0.9), tok/s; not a registered cell | 37.4 | 42.9 | 0.872 (0.871 to 0.875) | BEHIND | 42.9 | 0.873 (0.872 to 0.875) | BEHIND |
| peak host footprint over the session, MiB | 7,574.5 | 5,463.5 | goinfer 1.39 times | LEVEL | 4,721.3 | goinfer 1.60 times | LEVEL |

- **The capped cells.** goinfer's six first-token readings at 3,900 were 23,368, 24,710, 25,075, 24,773, 24,743 and 24,506 ms. Their
  spread, (max - min) ÷ mean, is 7.0%, over the registered 5% cap, so the grader gives AMBIGUOUS whatever the pairs say. Under the
  decision rule such a row is published with its pair values and no claim, and is not re-run to resolve it. The fastest reading is the
  first one; why is not known. Even that reading is about twice either peer's slowest.
- **The memory label.** LEVEL is the registered label, not a finding that the engines use the same memory. It compares footprints run by
  run through the session and needs every run to differ by more than 5% in one direction. The 512-token runs pair at 0.98 to 1.20 and
  the later ones at 1.30 to 1.60, so the rule does not give HIGHER. goinfer's whole-session peak is the highest of these three.

**mlx-lm failed on memory again, and its limit did not bind.** Its server log holds 21 tracebacks ending in Metal's `Insufficient Memory`,
its prompt cache reached 8.26 GB in 10 sequences and its peak footprint was 12,529 MiB, as on 2026-12-17. The flag was on its command
line (3,174 MiB), but mlx-lm 0.32.2 reads it only where a request joins a running batch. The suite sends a seed, which takes mlx-lm's
single-request path, and nothing trims the cache there. **So these rows are mlx-lm at its default cache, not limited,** and the
amendment's aim of one limit for every engine was not met for it.

| mlx-lm cell | what was recorded | grader's outcome |
|---|---|---|
| decode at 3,900, greedy | no completions | VOID (no runs recorded) |
| first token, 3,900 tokens | 2 of 6 requests gave no first token | VOID (token gate) |
| decode at 128, greedy | 65.1 and 65.4 tok/s: 2 runs of the registered 3, 399 tokens (gate `short`) | BEHIND, 0.583 and 0.586 |
| first token, 512 tokens | median 1,118 ms; mlx-lm's spread 6.4%, over the 5% cap | AMBIGUOUS-LOW (capped), 0.598 to 0.637 |
| decode at 128, sampled (not a registered cell) | 62.3, 62.5, 62.5 tok/s | BEHIND, 0.598 to 0.600 |

As on 2026-12-17, the decode-at-128 BEHIND rests on two runs from a session that then failed. Peak memory against mlx-lm: LOWER.

**The runner marked this job FAILED; no cell failed for the reason it gives.** The job exited 0. The runner also fails a job whose log has the
word `VOID`, and it matched `# cell VOID at start: load 5.66 above half of 8 cores; re-running in place`. That is llama.cpp's start:
the idle gate held it for 106 s, the void rule then refused it twice on load (5.66 and 4.73), and it started at a load of 3.68 with 16.1%
of the CPUs busy. Nothing was timed during the hold, and the refused starts are in the records (`void_starts`). What loaded the
machine is not recorded. Ollama started at 16% busy, goinfer at 3.4% and mlx-lm at 3.1%.

**What is not shown.** The peers at their default prompt cache: those cells were VOID, so there is no valid reading of them on this
machine. Nothing here is a v0.27.0 reading, and none of it is paired with a number from 2026-12-17.

**Files.** As in the section above, with the same two header lines left out of `run.log` and the home-directory prefix shortened to `~`.

### Ryzen 9 5900XT, CPU only, clock boost off, 2026-12-19 13:47–14:29 PST (memory at 2,133 MT/s)

Run as the amendment of 2026-12-19 registered it (`run-x86.sh`, under the exclusive timing lock, the photo server's two containers paused and resumed after it).
goinfer v0.27.0 (`3e61316ee`), Ollama 0.40.24, llama.cpp v1.2.0, Ollama 0.32.5 on the bridge arm, each at its default thread count with the GPU hidden. Clock boost read
0 at all 506 readings, and no core was seen above 3.29 GHz. Raw records, the grader's output, the boost readings and the servers' logs are in
[`results-x86-2026-12-19/`](results-x86-2026-12-19/) (home paths and the host name replaced).

**What stopped, and what is void:**

- **A first start at 13:45 PST stopped after 4 seconds, before any cell.** The script cleared the variable by which the suite knows that its own job holds the
  timing lock, so the suite refused. One line was changed; nothing it measures. Log: `job-1-lock-fault.log`.
- **Phi-3 mini: the harness marked all eight rows void, wrongly; they are valid.** See "The void marks on Phi-3 mini" below. Corrected on 2026-12-19, after the figures were seen.
- **Starts above the load cap** (a 1-minute load over 8, left by the server before) were re-taken in place 17 times, two of them for the bridge; every graded session then started at 2.9 to 7.8.

**Decode, tokens a second** (three runs an arm; pairs are goinfer ÷ peer):

| model | depth | peer | goinfer tok/s | peer tok/s | pairs | outcome | host MiB goinfer / peer |
|---|---|---|---|---|---|---|---|
| 0.5B | 128 | Ollama | 66.2 | 68.2 | 0.970, 0.974, 0.970 | AMBIGUOUS-LOW | 835 / 1,115 (LOWER) |
| 0.5B | 128 | llama.cpp | 66.2 | 71.1 | 0.933, 0.934, 0.931 | BEHIND | 835 / 1,079 (LOWER) |
| 0.5B (sampled) | 128 | Ollama | 63.7 | 68.0 | 0.934, 0.936, 0.936 | BEHIND | 835 / 1,115 (LOWER) |
| 0.5B (sampled) | 128 | llama.cpp | 63.7 | 70.9 | 0.896, 0.899, 0.897 | BEHIND | 835 / 1,079 (LOWER) |
| 0.5B | 3,900 | Ollama | 46.7 | 52.8 | 0.884, 0.886, 0.883 | BEHIND | 835 / 1,115 (LOWER) |
| 0.5B | 3,900 | llama.cpp | 46.7 | 40.3 | 1.155, 1.160, 1.161 | AHEAD | 835 / 1,079 (LOWER) |
| 1.5B | 128 | Ollama | 23.9 | 28.1 | 0.846, 0.848, 0.847 | BEHIND | 1,916 / 2,169 (LEVEL) |
| 1.5B | 128 | llama.cpp | 23.9 | 28.0 | 0.848, 0.851, 0.852 | BEHIND | 1,916 / 2,705 (LOWER) |
| 1.5B | 3,900 | Ollama | 19.2 | 23.3 | 0.819, 0.823, 0.825 | BEHIND | 1,916 / 2,169 (LEVEL) |
| 1.5B | 3,900 | llama.cpp | 19.2 | 18.5 | 1.034, 1.041, 1.041 | AHEAD | 1,916 / 2,705 (LOWER) |
| phi3-mini | 128 | Ollama | 10.1 | 12.0 | 0.846, 0.845, 0.846 | BEHIND | 8,381 / 12,206 (LEVEL) |
| phi3-mini | 128 | llama.cpp | 10.1 | 12.0 | 0.848, 0.848, 0.847 | BEHIND | 8,381 / 13,347 (LOWER) |
| phi3-mini | 3,900 | Ollama | 6.2 | 6.9 | 0.897, 0.898, 0.899 | BEHIND | 8,381 / 12,206 (LEVEL) |
| phi3-mini | 3,900 | llama.cpp | 6.2 | 6.7 | 0.929, 0.927, 0.929 | BEHIND | 8,381 / 13,347 (LOWER) |

**First token, milliseconds** (six requests an arm; pairs are peer ÷ goinfer):

| model | prompt tokens | peer | goinfer ms (median) | peer ms (median) | median pair | outcome | host MiB goinfer / peer |
|---|---|---|---|---|---|---|---|
| 0.5B | 512 | Ollama | 458 | 518 | 1.136 | AMBIGUOUS-HIGH | 835 / 1,115 (LOWER) |
| 0.5B | 512 | llama.cpp | 458 | 550 | 1.196 | AMBIGUOUS-HIGH | 835 / 1,079 (LOWER) |
| 0.5B | 3,900 | Ollama | 4,516 | 4,848 | 1.074 | AHEAD | 835 / 1,115 (LOWER) |
| 0.5B | 3,900 | llama.cpp | 4,516 | 4,786 | 1.059 | AHEAD | 835 / 1,079 (LOWER) |
| 1.5B | 512 | Ollama | 1,400 | 1,106 | 0.792 | BEHIND | 1,916 / 2,169 (LEVEL) |
| 1.5B | 512 | llama.cpp | 1,400 | 1,244 | 0.890 | BEHIND | 1,916 / 2,705 (LOWER) |
| 1.5B | 3,900 | Ollama | 11,859 | 10,153 | 0.855 | BEHIND | 1,916 / 2,169 (LEVEL) |
| 1.5B | 3,900 | llama.cpp | 11,859 | 10,495 | 0.885 | BEHIND | 1,916 / 2,705 (LOWER) |
| phi3-mini | 512 | Ollama | 3,485 | 2,861 | 0.825 | BEHIND | 8,381 / 12,206 (LEVEL) |
| phi3-mini | 512 | llama.cpp | 3,485 | 2,977 | 0.857 | BEHIND | 8,381 / 13,347 (LOWER) |
| phi3-mini | 3,900 | Ollama | 31,732 | 25,607 | 0.809 | BEHIND | 8,381 / 12,206 (LEVEL) |
| phi3-mini | 3,900 | llama.cpp | 31,732 | 26,115 | 0.822 | BEHIND | 8,381 / 13,347 (LOWER) |

- Sampled is temperature 0.8, top-k 40, top-p 0.9; the grader reads it on the 0.5B only. Memory is the server's peak over the whole session, both depths together.
- Phi-3 mini at 3,900 tokens: full attention; the file omits the 2,047-token window, and replies break down at this length.
- **The bridge** (1.5B decode at 128, reported, not graded): Ollama 0.32.5 read 26.5 tok/s beside 28.1 for 0.40.24 in the same job, so Ollama's releases moved this cell by about 6%.

**The void marks on Phi-3 mini: a harness fault, found after the figures were seen.**

- **The rule,** written on 2026-12-14, before the run: on Linux a session is void when the server's own `VmSwap` rose above 0, and system swap is recorded as context.
- **What was read.** The server's process tree was read every second, child processes included: peak `VmSwap` 0 in every session of both runs. System swap grew by 10.3 MB in
  Ollama's session and 0.04 MB in llama.cpp's, with over 59 GB available.
- **The fault.** `bench-peer-suite` at `362ed3afb` ran in process scope, and its end-of-session check applied the rule. But its swap watch had already written a void from system
  swap, whatever the scope, and nothing cleared it. The earlier version of this section repeated that mark as if it were the rule.
- **The correction.** The rows above are the first run, graded by the same grader with the registered rule. The void marks stay in the raw files; [`regrade.py`](results-x86-2026-12-19/regrade/regrade.py)
  applies the rule to copies of them, and no other model's row changes. As the harness marked them, all eight were VOID; by the rule, all eight are BEHIND.

**A second run, 14:36 to 15:06 PST,** was made because of those marks (`RETRY=1 bash run-x86.sh`, the same pins, options and lock; boost 0 at all 358 readings). The harness marked it void the same
way (system swap +48.4 and +21.8 MB, the servers' own 0). The first run is the registered result; the second is reported beside it and replaces nothing. Median pairs (above 1, goinfer is faster):

| | tokens | peer | first run (registered) | second run | outcome, first / second |
|---|---|---|---|---|---|
| decode | 128 | Ollama | 0.846 | 0.845 | BEHIND / BEHIND |
| decode | 128 | llama.cpp | 0.848 | 0.845 | BEHIND / BEHIND |
| decode | 3,900 | Ollama | 0.898 | 0.898 | BEHIND / BEHIND |
| decode | 3,900 | llama.cpp | 0.929 | 0.939 | BEHIND / BEHIND |
| first token | 512 | Ollama | 0.825 | 0.832 | BEHIND / BEHIND |
| first token | 512 | llama.cpp | 0.857 | 0.868 | BEHIND / BEHIND |
| first token | 3,900 | Ollama | 0.809 | 0.806 | BEHIND / BEHIND |
| first token | 3,900 | llama.cpp | 0.822 | 0.823 | BEHIND / BEHIND |

**This campaign's other Linux voids.** No other session ran under process scope and was marked void: 0.5B, 1.5B and the bridge carry no mark. The CUDA rows of 2026-12-13 voided on system swap under the
rule in force for them then, system-wide growth, so they stand: Phi-3 mini's first token at 512 against llama.cpp, the 26B's decode against llama.cpp, and the 26B's first token against llama.cpp (twice).

The registration's 7B and gpt-oss 20B cells, not in this job, ran the same evening: the next section.

### Ryzen 9 5900XT, CPU only, clock boost off: 7B and gpt-oss 20B, 2026-12-19 21:40–22:13 PST (memory at 2,133 MT/s)

Run as the second amendment of 2026-12-19 registered it (`LARGE=1 run-x86.sh`, one job under the exclusive timing lock). goinfer v0.27.0, Ollama 0.40.24, llama.cpp v1.2.0, the GPU hidden. Boost read 0 at all
404 readings, and no core was seen above 3.29 GHz. No cell is void. Eleven starts above the load cap waited and were re-taken in place; every session then started at 3.1 to 7.6. Raw records:
[`large-7b-gptoss/`](results-x86-2026-12-19/large-7b-gptoss/) (home paths and the host name replaced).

**Decode, tokens a second** (three runs an arm; pairs are goinfer ÷ peer):

| model | depth | peer | goinfer tok/s | peer tok/s | pairs | outcome | host MiB goinfer / peer |
|---|---|---|---|---|---|---|---|
| 7B | 128 | Ollama | 6.3 | 6.6 | 0.957, 0.958, 0.960 | BEHIND | 4,703 / 5,323 (LOWER) |
| 7B | 128 | llama.cpp | 6.3 | 6.6 | 0.956, 0.958, 0.960 | BEHIND | 4,703 / 8,241 (LOWER) |
| 7B (sampled) | 128 | Ollama | 6.3 | 6.6 | 0.954, 0.953, 0.953 | BEHIND | 4,703 / 5,323 (LOWER) |
| 7B (sampled) | 128 | llama.cpp | 6.3 | 6.6 | 0.954, 0.954, 0.960 | BEHIND | 4,703 / 8,241 (LOWER) |
| gpt-oss 20B | 128 | Ollama | 10.8 | 11.6 | 0.935, 0.940, 0.937 | BEHIND | 10,938 / 12,107 (LOWER) |
| gpt-oss 20B | 128 | llama.cpp | 10.8 | 11.5 | 0.941, 0.944, 0.944 | BEHIND | 10,938 / 21,723 (LOWER) |

**First token, milliseconds** (six requests an arm; pairs are peer ÷ goinfer):

| model | prompt tokens | peer | goinfer ms (median) | peer ms (median) | median pair | outcome | host MiB goinfer / peer |
|---|---|---|---|---|---|---|---|
| 7B | 512 | Ollama | 6,607 | 4,760 | 0.720 | AMBIGUOUS-LOW | 4,703 / 5,323 (LOWER) |
| 7B | 512 | llama.cpp | 6,607 | 5,385 | 0.816 | AMBIGUOUS-LOW | 4,703 / 8,241 (LOWER) |
| gpt-oss 20B | 512 | Ollama | 6,800 | 3,633 | 0.534 | BEHIND | 10,938 / 12,107 (LOWER) |
| gpt-oss 20B | 512 | llama.cpp | 6,800 | 3,644 | 0.536 | BEHIND | 10,938 / 21,723 (LOWER) |

- **The 7B's first token is AMBIGUOUS-LOW only by the spread rule.** Every pair is far below 0.97 (0.711 to 0.725 against Ollama, 0.767 to 0.821 against llama.cpp), but goinfer's first request took
  6,961 ms against 6,579 to 6,674 for the other five, a spread of 5.7%, and the rule gives no BEHIND or AHEAD to a cell whose spread is above 5%. It is published with its pairs and no claim.
- **gpt-oss's first token** was timed by the token count on all six requests of all three engines, 519 prompt tokens each, so the three are read the same way.
- Memory is the server's peak over the whole session.

**Reported, not graded: goinfer does not reuse a conversation on gpt-oss on the CPU.** The suite also sends each server the same prompt again with a line added. The 7B answers in 0.38 s on goinfer (0.31 s on both
peers). gpt-oss takes 7.0 s on goinfer, as long as the first time, and 0.36 and 0.35 s on Ollama and llama.cpp. An untimed check afterwards with the request log on shows 0 tokens reused, on an ordinary second turn too
(583 tokens read again; the 7B reused 737 of 753): [`reuse.log`](results-x86-2026-12-19/large-7b-gptoss/reuse.log). The cause is in the code: the CPU keeps exactly the last 128 positions for gpt-oss's
windowed layers, so stepping back even one token loses a position it needs, and `decoder/sequence_state.go:cpuSequenceState.ReusablePrefix` declines. The server's start-up line still says `session reuse: on`.

All of this machine's registered cells have now run.
