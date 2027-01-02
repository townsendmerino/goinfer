# Peer refresh against llama.cpp v1.3.0, the CUDA machine (registered 2027-01-01, before any timed cell)

**Status: rules registered, with the amendment at the end.** This is the registration of the
[2026-12-23 refresh](../peer-refresh-post-v0.27.0-2026-12/registration.md) with its rules and cells for the CUDA machine kept. What changed is in
"Amendment, 2027-01-01", and where the two differ the amendment holds. The M1 Pro's parts and the v0.27.0 comparison are not run.

**Question.** llama.cpp v1.3.0 (2026-12-31) says it is faster for MoE models larger than the card and on its CUDA and CPU kernels. Where does goinfer stand
against it, and against Ollama's current release, on first token, decode and peak memory?

## Cells

Two goinfer arms, one binary: **headline** (no `-quant` flag) and **second** (`-quant int4`). Context 4,096 unless stated.

| part | machine | models | first token at | decode at | arms | est. |
|---|---|---|---|---|---|---|
| `dense` | RTX 2070 SUPER, 8 GB, CUDA | Qwen2.5-Coder 0.5B and 1.5B, Qwen2.5 7B, Gemma 3 1B | 128, 512, 3,900 | 128, 3,900 | headline `q4k`, second int4, Ollama, llama.cpp | 25 min |
| `phi3` | the same | Phi-3 mini | 128, 512, 1,024 | 128, 1,024 | headline `q4k`, Ollama, llama.cpp | 5 min |
| `moe` | the same | Gemma 4 26B-A4B, context 2,048 | 512 | 128 | goinfer **int4**, Ollama, llama.cpp | 10 min |
| `moe-fit` | the same | the same | 512 | 128 | goinfer **int4**, llama.cpp `--moe-cache-fit` | 5 min |
| `long` | the same | Qwen3.6-35B-A3B, context 32,768 | the four-request conversation | | goinfer **int4** (A), llama.cpp (B), llama.cpp `--moe-cache-fit` (C), A B C C B A | 25 min |
| `x86` | Ryzen 9 5900XT, CPU, boost as found | 0.5B, 1.5B; Phi-3 mini at the `phi3` depths | 512, 3,900 | 128, 3,900 | goinfer default, Ollama, llama.cpp | 40 min |

- **The MoE rows are int4, not `q4k`.** CUDA's cached MoE kernels take int4 experts only (`backend/cuda/resident.go:cudaResident.upExperts`), so
  both are started at int4 and labelled so. See "Before the first timed cell", item 3.
- **Phi-3 mini stops at 1,024 tokens** because goinfer applies the model's 2,047-token window and the peers do not. It has no int4
  arm: int4 degrades its output (`decoder/actquant_hazard.go:ActivationQuantHazard`). Its default is `q4k` on every backend here.
- **Off CUDA the default is int4** for the Qwen models, so "goinfer default" there is int4.
- **`x86` runs with CPU boost as the machine has it** (changed 2026-12-23, before any run; boost read 1 that day). It was registered
  with boost off, which needs a manual switch before every run. The setting is noted beside the rows instead. With boost on, this
  machine's clock has dropped to 0.7 to 0.8 GHz while an engine reads a prompt, though not for goinfer on Phi-3 mini
  ([KS10](../ks10-x86-peers-2026-12-03/README.md), "Why boost off"), so its first-token times may be slower than another 5900XT's.
- **Not here:** WebGPU (its first-token cells are being re-read under their own registration), speech, and November's decode depths of 512, 2,048 and 8,000.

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

## Amendment, 2027-01-01: the pins, one new arm, and the x86 stop (before any timed cell)

- **goinfer `e0e51e4d0`** (main that day), aikit v2.4.0, go 1.27.2, `CGO_ENABLED=0`, from a clean detached worktree. `repotool` is from the same tree.
- **llama.cpp v1.3.0** (`f1abd29`), built with v1.2.0's CUDA options; `x86` uses the same build with the card hidden, as in December. A CPU-only build was made and is not
  used. **Ollama v0.40.26**, the latest release, on the model store made for 0.40.25, because the disk has no room for a second one. [`run.sh`](run.sh)
  checks every hash before each run.
- **Machine:** Ryzen 9 5900XT, 62 GiB at 2,133 MT/s, Linux 7.3.8, driver **620.85.02** (620.70.06 on 2026-12-23), boost on, governor `powersave`. Somebody is logged in to
  the desktop: 604 MiB of the card is in use at idle, 15 MiB of it the compositor's CUDA context. The home filesystem is 99% full. The photo server is paused.
- **The machine stopped uncleanly at 14:47 PST that day** and came back at 16:19, with no error in its kernel log. The cause is not known. After every part `run.sh`
  reads the kernel log and stops on a GPU, memory, processor, thermal or disk error.
- **No time is compared with December's.** Only ratios inside this session are graded. December's ratio is printed beside each new one as context: between the two
  are another driver, kernel, desktop share of the card, goinfer commit and peer versions, so a changed ratio has no single cause.

**The new arm.** v1.3.0's MoE expert cache is off by default, and `--moe-cache-fit` turns it on and picks its settings. On the 26B (`moe-fit`, a session of its own with
goinfer read again beside it) and on the 35B's conversation (passes C1 and C2), llama.cpp runs once at its defaults and once with that flag. The settings it prints
are kept in the record. Its log names one more knob (`--moe-cache-cpu-share`), found by a tuning script; that is not run, so this arm is the automatic fit, not
the best llama.cpp can be tuned to.

- **Labels:** "llama.cpp" alone is the default arm. The other is always written "llama.cpp `--moe-cache-fit`".
- **A claim of being ahead of llama.cpp on a model larger than the card needs AHEAD against both arms.** Ahead of the default arm only is written as exactly that.
- **BEHIND the fit arm** is published as BEHIND, and is the baseline for the expert-cache work; it changes no goinfer default.
- **A row that goes to BEHIND by more than 10% and was not BEHIND in December** is published and reported to the maintainer.
- `long` is graded by [`grade_lc.py`](grade_lc.py), A1 with B1 and A2 with B2, then with `fit`, A1 with C1 and A2 with C2. C's passes are in the middle of the run and A's at its ends.
- **Void rule for `long`:** the harness now applies the 2026-12-23 decision itself: only the pass's own server swapping, or a missing reading, voids it.

**`x86` has a clock check first.** In December its clock fell to about 0.7 GHz when a prompt was read on 16 or more threads, and the maintainer stopped the part because the rows would
have described the fault. Nothing is known to have been repaired. Before its timed cells, untimed: llama.cpp at its default threads reads a 3,900-token prompt on the 1.5B with the
clock logged once a second. If the median clock with 16 or more CPUs busy is under 2.0 GHz, `x86` is not run, no x86 row changes, and the maintainer decides. Otherwise it runs as registered.

**Preflight, 16:52 to 17:07 PST, untimed.** All the servers of `dense`, `phi3`, `moe`, `moe-fit` and `long` loaded and answered, and no kernel error was logged. goinfer loads the five dense
models at `q4k` and, with `-quant int4`, four of them at int4, all on the card, and both MoE models at int4. **The 26B now runs on llama.cpp,** so it has that
arm. With `--moe-cache-fit` llama.cpp chose a 3,320 MiB cache for the 26B (27% of its experts) and 2,708 MiB for the 35B (20%). goinfer's expert cache
held 40 slots a layer on the 26B and 52 on the 35B (54 in December).

**The x86 clock check failed:** median 800 MHz over 77 samples with 16 or more CPUs busy. **`x86` is not run.** The published x86 rows stay.

**Expected:** `dense`, `phi3`, `moe`, `moe-fit`, `long` in that order, start about 17:10 PST, finish about 17:55.

## Record note, 2027-01-01 (after the run)

- **Ran 17:08 to 17:36 PST.** The first `moe-fit` session was VOID: goinfer's server swapped 122.1 MiB. The part was run again at 17:36 to 17:39 under the same rules, and only
  that run is graded. The re-run was decided on the void alone.
- Nothing else was void, no kernel error was logged, and no rule changed. Results: [`README.md`](README.md).
- **The 14:47 stop, 2027-01-01:** the maintainer said that day that it was a power cut. The amendment above was written before that was known.
- **`x86`, 2027-01-01:** the maintainer decided that day to keep the 2026-12-19 x86 rows until the clock fault is fixed.
