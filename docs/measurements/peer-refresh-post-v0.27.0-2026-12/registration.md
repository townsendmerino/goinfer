# Peer refresh after v0.27.0, with `q4k` as the CUDA headline (registered 2026-12-23, before any run)

**Status: rules registered.** No cell is timed on a machine until a dated amendment below fills in its pins.

**Question.** Where does goinfer stand now against each peer's current release on first token, decode and peak memory? The CUDA
rows in `docs/benchmarks.md` are from November, on another driver. Prefill on CUDA and int4 decode on Metal have changed since
v0.27.0, and a Q4_K `.gguf` with no `--quant` now loads on CUDA at `q4k` instead of int4.

**Decision, 2026-12-23: `q4k` is the CUDA headline,** because it is what a user gets with no flags. int4 is the second arm.

## Cells

Two goinfer arms, one binary: **headline** (no `-quant` flag) and **second** (`-quant int4`). Context 4,096 unless stated.

| part | machine | models | first token at | decode at | arms | est. |
|---|---|---|---|---|---|---|
| `dense` | RTX 2070 SUPER, 8 GB, CUDA | Qwen2.5-Coder 0.5B and 1.5B, Qwen2.5 7B, Gemma 3 1B | 128, 512, 3,900 | 128, 3,900 | headline `q4k`, second int4, Ollama, llama.cpp | 25 min |
| `phi3` | the same | Phi-3 mini | 128, 512, 1,024 | 128, 1,024 | headline `q4k`, Ollama, llama.cpp | 5 min |
| `moe` | the same | Gemma 4 26B-A4B, context 2,048 | 512 | 128 | goinfer **int4**, Ollama | 10 min |
| `long` | the same | Qwen3.6-35B-A3B, context 32,768 | the four-request conversation | | goinfer **int4**, llama.cpp, A B B A | 25 min |
| `x86` | Ryzen 9 5900XT, CPU, boost as found | 0.5B, 1.5B; Phi-3 mini at the `phi3` depths | 512, 3,900 | 128, 3,900 | goinfer default, Ollama, llama.cpp | 40 min |
| `metal` | Apple M1 Pro, 16 GB, Metal | 0.5B, 1.5B, 7B; Phi-3 mini at the `phi3` depths | 512, 3,900 | 128, 3,900 | goinfer default, Ollama, llama.cpp, mlx-lm | 30 min |
| `arm64` | the same, CPU | Phi-3 mini | 128, 512, 1,024 | 128, 1,024 | goinfer default, Ollama, llama.cpp | 10 min |

- **The MoE rows are int4, not `q4k`.** CUDA's cached MoE kernels take int4 experts only (`backend/cuda/resident.go:cudaResident.upExperts`), so
  both are started at int4 and labelled so. See "Before the first timed cell", item 3.
- **Phi-3 mini stops at 1,024 tokens** because goinfer applies the model's 2,047-token window and the peers do not. It has no int4
  arm: int4 degrades its output (`decoder/actquant_hazard.go:ActivationQuantHazard`). Its default is `q4k` on every backend here.
- **Off CUDA the default is int4** for the Qwen models, so "goinfer default" there is int4.
- **`x86` runs with CPU boost as the machine has it** (changed 2026-12-23, before any run; boost read 1 that day). It was registered
  with boost off, which needs a manual switch before every run. The setting is noted beside the rows instead. With boost on, this
  machine's clock has dropped to 0.7 to 0.8 GHz while an engine reads a prompt, though not for goinfer on Phi-3 mini
  ([KS10](../ks10-x86-peers-2026-12-03/README.md), "Why boost off"), so its first-token times may be slower than another 5900XT's.
- **Not here:** WebGPU (its first-token cells are being re-read under their own registration), speech, the 26B on llama.cpp
  (void twice on 2026-12-13), and November's decode depths of 512, 2,048 and 8,000.

## How each part runs

`repotool bench-peer-suite` at its defaults (3 runs a decode cell, 6 requests a first-token cell, greedy, one server a model and
engine), under the machine's exclusive timing lock. `S` is the goinfer server; peers come from `OLLAMA_BIN`, `OLLAMA_MODELS` and `LLAMACPP_BIN`.

```bash
# dense
BENCH_REQUIRE_BACKEND=1 GOINFER_SERVE_CUDA=$S GOINFER_SERVE_CUDA_OLD=$S BENCH_GOINFER_OLD_ARGS="-quant int4" \
BENCH_QUANT_OVERRIDE="0.5B=default,1.5B=default,7B=default,gemma3-1b=default" \
repotool bench-peer-suite -backend cuda -load-cap 8 -models 0.5B,1.5B,7B,gemma3-1b \
  -engines goinfer,goinfer_old,ollama,llamacpp -prefill-depths 128,512,3900 $OUT/dense
# moe: BENCH_PROMPTS is the file with the calibrated M26:512 prompt (sha256 4f07c0bf…)
BENCH_REQUIRE_BACKEND=1 GOINFER_SERVE_CUDA=$S BENCH_PROMPTS=$M26_PROMPTS repotool bench-peer-suite -backend cuda -load-cap 8 \
  -models M26 -engines goinfer,ollama -ctx 2048 -prefill-depths 512 -decode-depths 128 -ollama-num-gpu 0 -sampled-models none $OUT/moe
```

- `phi3`, `x86`, `metal` and `arm64` are the `dense` command without the second arm, with their row's backend, models, engines and depths,
  and every model set to `default` in `BENCH_QUANT_OVERRIDE`. Phi-3 mini is always its own command, for its depths. The M1 Pro parts leave
  `-load-cap` at its default (4). `metal` names each MLX checkpoint with `-mlx-model`. `x86` hides the card with
  `CUDA_VISIBLE_DEVICES=-1` and `GGML_VK_VISIBLE_DEVICES=-1`.
- `long` is `lc_pass` of [`run-cuda.sh`](../peer-refresh-v0.27.0-2026-12/run-cuda.sh), with `-quant int4` added to goinfer's flags.

## Grading

Bands, the 5% spread cap, the token and decode-path gates, the memory labels and the void rule are those of
[the v0.27.0 refresh](../peer-refresh-v0.27.0-2026-12/README.md): AHEAD when every pair is above 1.03, BEHIND when every pair is below
0.97, LEVEL when all are between, AMBIGUOUS otherwise. A void cell re-runs in place; three in a row stop it.

- **Headline:** `repotool bench-peer-grade $OUT/dense`. The grader pairs only the `goinfer` engine with the peers.
- **Second arm:** `split_arms.py $OUT/dense $OUT/dense-int4`, then the same grader. [The script](split_arms.py) puts the int4 arm in
  goinfer's place, so both arms are graded against the same peer runs. It stops if either arm loaded another quant than registered.
- **`x86` first token:** the clock is read every 5 s, and each row prints the median clock of each engine. Where two engines' clocks are
  more than 10% apart, the row is published with its figures and that note, and claims neither AHEAD nor BEHIND.
- **`long`:** [`grade_lc.py`](../peer-refresh-v0.27.0-2026-12/grade_lc.py).

## What each outcome means

- **Every graded row is published,** BEHIND rows included. AMBIGUOUS rows carry their pairs and no claim. No row re-runs for its result.
- **A CUDA claim with no quant named rests on the `q4k` arm alone.** int4 stands beside it, labelled `--quant int4`. The better arm is
  never picked cell by cell. If int4 is ahead of a peer where `q4k` is not, the text says exactly that.
- **No default changes on this run.** int4 beating `q4k` is reported to the maintainer.
- **Expected, not a bar:** laying in-process gains over the 2026-12-13 readings, int4's first token on the 1.5B passes Ollama's at 512
  and 3,900 tokens, and `q4k`'s may not.
- **Replaced rows** move to `docs/legacy-benchmarks.md`. No ratio is taken against an earlier session.

## Tier, stopping rule and cost

Testing tier 2: published peer ratios exist only on released models served end to end. By day, fixed N, no early stop. The estimates
come from the suite's December wall times (about 70 s a server on the M1 Pro, 260 s on x86); the 7B on Metal is a guess. **Caps:**
CUDA parts together 2 hours, `x86` 75 minutes, M1 Pro parts together 90 minutes. A load the fit guard refuses is reported, not forced;
on the M1 Pro it may go to the night queue.

## Before the first timed cell (one dated amendment a machine)

1. **One goinfer commit on `main`, the same for both machines,** built from a clean tree: commit, binary sha256, aikit version. Speed
   changes merged later are not in these rows.
2. **Peers at their latest release that day:** version, build options, hashes. On 2026-12-23 those are Ollama v0.40.25, llama.cpp
   v1.2.0 and mlx-lm 0.32.2. Gemma 3 1B has no tag in the current Ollama stores and needs one made from the same GGUF.
3. **What the two MoE GGUFs do with no flags on CUDA:** answered 2026-12-23, untimed. The 26B loaded at `q4k` and decoded on the CPU.
   `4169173a6` fixes that: both files now load at int4 on the card with no flags. The pinned commit must contain it.
4. **Checkpoints** on fast local disk with their hashes; the fit check of every load; `-preflight-only` clean for every part.
5. **Machine state:** driver, memory speed, boost, other users of the card. The desktop's share of VRAM and the photo server matter most
   to `moe` and `long`. Boost is read and written down, never changed.
6. **Start and expected finish,** in Pacific time.

**Beside these, not graded:** the 1.5B on CUDA with no flags, v0.27.0 against the pinned commit, 4 pairs, first token at 512 and decode at
128, as in [the release check](../release-check-v0.27.0-2026-12-22/README.md). It read 0.858× on decode before `q4k` decode was sped up.

## Amendment, 2026-12-23: the pins both machines share, and the M1 Pro's (before its first timed cell)

- **goinfer `4169173a6`,** aikit v2.4.0, go 1.27.2, `CGO_ENABLED=0`, from a clean detached worktree on each machine. The harness is
  `repotool` from the same tree.
- **Peers:** Ollama v0.40.25, llama.cpp v1.2.0 (`7b923e6`), mlx-lm 0.32.2 with mlx 0.32.5: each the latest release today. The older
  Ollama tags hold re-written files whose tensors and metadata match the registered `.gguf` files exactly.
- **[`run.sh`](run.sh) holds every binary, checkpoint and prompt hash,** checks them before each run, and is the command for each part.
- **M1 Pro:** macOS 26.7.3, 16 GB, on mains power, the maintainer's apps open. The preflight passed for all 19 servers at 19:58 to 20:01 PST:
  goinfer decodes on Metal at int4 for the Qwen models and `q4k` for Phi-3 mini, and on the CPU at `q4k` for `arm64`. Swap did not grow.
- **Two settings carried over for 16 GB of memory, not named above:** the peers' saved prompt KV is held to goinfer's own budget, a tenth of
  RAM (1,638 MiB; mlx-lm 3,174 MiB because its figure includes the running request), and the idle gate allows 20% busy CPUs.
  Both are those of 2026-12-18 and 2026-12-21.
- **Expected:** `metal`, `metal-phi3`, `arm64` in that order, start about 20:06 PST, finish about 21:00.

## Amendment, 2026-12-23: the RTX 2070 SUPER machine (before its first timed cell)

- **Machine:** Ryzen 9 5900XT, 62 GiB at 2,133 MT/s, Linux 7.3.4; RTX 2070 SUPER, driver 620.70.06; CPU boost on, governor `powersave`. The
  desktop holds 117 MiB of the card. The photo server is paused for the runs.
- **llama.cpp v1.2.0 was rebuilt with CUDA,** with v1.1.1's options; the v1.2.0 build already on the machine was CPU-only. The same build runs
  `x86`, with the card hidden.
- **Preflight, 20:01 to 20:17 PST, all parts passed.** On CUDA with no `-quant`, goinfer loads all five dense models at `q4k`, and at int4 with
  `-quant int4`; the 26B and the 35B load at int4. In `long`, three of five one-request passes were void (swap grew twice, once by 0.01 MB; one
  memory stall) and passed when re-run, so voids are likely there.
- **`x86` clock:** read once a second, not every 5 s, and weighted by how busy each CPU is, as in KS10 ([`clocks.py`](clocks.py)).
- **The ungraded v0.27.0 comparison** is the `release` part: the suite's `-abba 2`, which gives 4 pairs.
- **Expected:** `dense`, `phi3`, `moe`, `long`, `release`, then `x86`; start about 20:20 PST, finish about 22:25.

## Record note, 2026-12-23, 20:20 PST: the 7B on Metal runs again in full (written before any reading was looked at)

The `metal` part stopped after the 7B's goinfer session: the harness could not find the Ollama tag's manifest, so it could not check that the
arms share a quant class. Ollama v0.40.25 writes new tags under `manifests-v2`, and `cmd/repotool/bench_peer_config.go:bpOllamaBlob` reads
only the older folder. The untimed preflight does not make this check, so it passed. The manifest was copied to the older folder, byte for
byte, for the two tags made that day (the 7B on the M1 Pro, Gemma 3 1B on the CUDA machine, the latter before its cells ran).

The 0.5B and 1.5B rows of that run are complete and stand. The 7B row comes only from a new part, `metal-7b`, with all four engines in one run;
the goinfer reading from the stopped run is kept in the raw data and not used.

## Record note, 2026-12-23, 20:45 PST: the long conversation is VOID, and one more run keeps both swap readings

`long` stopped at its first pass: goinfer's was void three times in a row on system swap growth of 4.1, 0.02 and 3.6 MB. The other CUDA parts
finished with no void. The timings of the void passes have not been read; the untimed preflight's one-request passes were (45 s for goinfer
and 53 s for llama.cpp on the first request).

Two written rules disagree. `long` as registered voids a pass on any system swap growth, the noise registry's definition. The v0.27.0 refresh's
later amendments, and the never-swap rule, let the server's own `VmSwap` decide on Linux and record system swap as context. Which one holds
for this part is the maintainer's decision, so it is not taken here.

**`long-kept`** runs once after `x86`: the same A B B A, flags and load gate. A pass with system swap growth or a memory stall is kept and marked,
not re-run, and each pass records both readings. Under the registered rule a marked pass is VOID and `long` stays ungraded; under the
per-process rule a pass is void only if its server's `VmSwap` rose above 0. The record will show both and publish neither before the decision.

**Decision, 2026-12-23, before `long-kept` ran: the server's own swap decides, on both machines.** A cell or pass is void only if its server
itself swapped (`VmSwap` above 0 on Linux); system swap and memory stalls are recorded beside it. This is the rule `repotool bench-peer-suite` already applies on Linux
(`-swap-scope process`), so every other part on that machine was judged by it too. The graded rows come from `long-kept` alone. The three void
passes of `long` stay in the raw data and are not graded, because they have no llama.cpp passes beside them. No cell on the
M1 Pro had been void for swap when this was decided.

## Record note, 2026-12-23, 20:50 PST: `x86` stopped by the maintainer, no row from it

The run was stopped after one of its nine sessions (goinfer on the 0.5B, 290 s against 100 s with boost off on 2026-12-19), because the machine's
clock had collapsed and the rows would have described the fault. **No x86 row is published from this run;** the 2026-12-19 rows (v0.27.0, boost off) stay.

What the clock log shows, for whoever repairs the machine: a median of 0.68 to 0.78 GHz whenever 16 or more logical CPUs were busy, against 4.2 GHz with 8 to 11
busy. The drop came within the first second of load after a minute of idle, and the CPU read 53 to 61 °C while it lasted, so the CPU's own temperature
limit does not explain it.

**`moe` and `long` may be affected.** Their peers run part of the model on the CPU, and no clock was logged during `moe`. A clock log runs beside
`long-kept`. No claim is published from either part until the clock's effect on the peer is known.

## Record note, 2026-12-23, 21:10 PST: `long-kept` graded, and the clock question on the partly-CPU rows answered

**`long-kept`** ran 20:52 to 21:01 PST, all four passes (A1 B1 B2 A2). No server's `VmSwap` rose above 0 (three of goinfer's 88 samples a pass
were unreadable), so no pass is void; the system-wide marks in the raw files (0.45 and 0.32 MB, one 21.9 ms stall) are context. Graded by
`../peer-refresh-v0.27.0-2026-12/grade_lc.py`, llama.cpp's seconds over goinfer's:

| request | goinfer s | llama.cpp s | pairs | outcome |
|---|---|---|---|---|
| r1, cold 16,375-token prompt, 1 token | 44.95, 44.89 | 52.67, 52.59 | 1.172, 1.172 | AHEAD |
| r2, 8,178 tokens added, 1 token | 24.54, 24.47 | 27.42, 27.38 | 1.117, 1.119 | AHEAD |
| r3, 2,070 tokens added, 1 token | 6.61, 6.59 | 7.11, 7.09 | 1.076, 1.076 | AHEAD |
| r4, the same prompt again, 64 tokens | 2.565, 2.558 | 1.799, 1.794 | 0.701, 0.701 | BEHIND |

- goinfer's r4 text (`920e5d836cc48823`) is the same in both passes and in the void passes read, and is not the reference (`911c867b688b927a`); r1
  to r3 match. The expert cache held 54 slots a layer here and 48 when the reference was made. Whether the slot count is the cause is not shown.
- llama.cpp again stops r4 at 60 tokens, so its r4 seconds cover 60 tokens against goinfer's 64.

**The clock did not hold a peer back on either part.** During `long-kept` llama.cpp kept about one CPU busy while reading prompts, at a median of 4.5 GHz.
For `moe`, Ollama's session was repeated alone with the clock logged (21:07 to 21:08 PST, not a graded row): 14 CPUs busy at a median of 4.3 GHz
while decoding, 30.3 tok/s against the graded session's 30.5, and first tokens of 1,193 to 1,238 ms against 1,206 to 1,246. Both parts may be published.

## Record note, 2026-12-23, 21:15 PST: what makes the x86 machine's clock collapse (boost on, no setting changed)

Four short tests, power from the package energy counter, clock and temperature four times a second:

| load | threads | clock, median or steady | package power | hottest Tctl |
|---|---|---|---|---|
| multiply-adds in registers, no memory traffic | 4 / 8 / 16 / 32 | 4.53 / 4.31 / 3.58 / 3.72 GHz | 120 / 145 / 132 / 135 W | 87 / 86 / 72 / 74 °C |
| memory reads, copies, and reads with multiply-adds | 16 and 32 | 4.45 to 4.49 GHz | 115 to 135 W | 61 to 68 °C |
| llama.cpp reading new 3,000-token prompts, 0.5B, GPU hidden | 8 / 12 | 4.28 / 4.05 GHz | 145 / 145 W | 81 / 77 °C |
| the same | 16 (twice) / 32 | **0.69, 0.71 / 0.83 GHz** | **75, 75 / 74 W** | 48, 52 / 72 °C (falling from the run before) |

- **Not temperature, and not total power.** The collapse was there in the first quarter second at 46.5 °C and 77 W; the same machine held 146 W at 12
  threads. Prompt reading on all 16 cores triggers it, and neither synthetic load did. A current limit or the board's protection fits that; none of these
  readings can tell which.
- **llama.cpp read prompts about four times as fast at 12 threads as at its default 16** (786 tokens/s against 202 and 186). One short run a width, not a
  graded row. The 2026-12-03 thread sweep, which found no faster width, was taken with boost off.
