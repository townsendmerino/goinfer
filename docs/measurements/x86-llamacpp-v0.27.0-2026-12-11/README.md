# x86 CPU against llama.cpp at the v0.27.0 candidate (2026-12-11)

**Answer.** At `a932c0499` goinfer is still behind llama.cpp on 20 of the 23 graded rows, but by much less than on
2026-12-05. It is ahead on one row and ambiguous on two. Every figure below was measured on an AMD Ryzen 9 5900XT with
CPU boost off (3.3 GHz ceiling; each cell's median clock was 3.22 to 3.28 GHz), the GPU hidden, goinfer at 32 workers,
llama.cpp b988 (`a37cc46`) at 16 threads, Q4_K_M GGUF checkpoints on local NVMe, greedy decoding, context 4096 and
64 tokens out.

- **Time to the first token:** 0.61 to 0.93× llama.cpp's speed on the eight BEHIND rows (2026-12-05: 0.50 to 0.72×).
  **Qwen2.5-Coder-0.5B at 3,900 tokens is AHEAD at 1.16×** (4.33 s against 5.01 s; 2026-12-05: 0.51×). The 0.5B at 512
  (r 1.20, both passes above 1) and the 7B at 512 (r 0.80) are AMBIGUOUS: goinfer's two passes differ by 6.9% and 6.3%,
  more than the 5% the rule allows.
- **Decode:** BEHIND on all 12 rows, 0.72 to 0.91× (2026-12-05: 0.60 to 0.90×). The long-prompt rows moved most:
  phi3-mini at 3,900 went from 0.60× to 0.85×, the 1.5B from 0.63× to 0.75× and the 0.5B from 0.65× to 0.74×.
- **The largest gaps now** are on the first token at 128 tokens: the 7B at 0.61× (2.02 s against 1.22 s) and the 1.5B
  at 0.62× (466 ms against 290 ms).
- **Peak memory, goinfer:** below llama.cpp's on four of the five models, and 117 MiB above it on phi3-mini: 5,988 MiB
  against 5,871, down from 8,657 MiB on 2026-12-05, because the KV cache is now f16 under `--kv auto` (see Setup).
- **Validity:** all 20 cells are valid and none was void.

This is a report, not a release gate: two passes a row, with the rules and the grader written and committed before the run
(commit 3feeb6382 in this tree). The registration was first committed at 11:41:48 PST on 2026-12-11, before any cell, as
`5352ba6c6` on the record's working branch, and was brought into this tree unchanged with that author time. The 2026-12-05 reading is [`ks16-x86-llamacpp-2026-12-05`](../ks16-x86-llamacpp-2026-12-05/README.md).
Each r on either date is measured inside its own session. Setting the two dates side by side compares two same-session
ratios across sessions; it is not a ratio across sessions.

**For the release notes** (the registered "some rows AHEAD" outcome): "On an x86 CPU (AMD Ryzen 9 5900XT, boost off,
3.3 GHz), goinfer v0.27.0 reaches 0.61 to 0.93× llama.cpp's speed to the first token on the rows where it is behind, and
is ahead on one (Qwen2.5-Coder-0.5B with a 3,900-token prompt, 1.16×). In decode it reaches 0.72 to 0.91× (2026-12-05:
0.50 to 0.72× and 0.60 to 0.90×)." The row-by-row table is below. The two AMBIGUOUS rows go in as ratios inside the
run's spread, outside both ends of the range.

## Registration (written 2026-12-11, before any cell; unchanged)

**Question.** Where does goinfer at `a932c0499` (the v0.27.0 candidate, aikit v2.2.1) stand against the same llama.cpp
binary on the rows of the 2026-12-05 comparison ([`ks16-x86-llamacpp-2026-12-05`](../ks16-x86-llamacpp-2026-12-05/README.md))?
Reported, not a gate: no new bar, and nothing ships or stops on it.

**Prior readings.** No x86 comparison against llama.cpp has been run since 2026-12-05. The two later x86 runs on the same
machine on 2026-12-05 (KS17 and its second arm) were in-process kernel microbenchmarks of the int4 prompt tile, not engine
comparisons, and the 2026-12-09 attention worker-cap re-screen (PF8e) was an in-process A/B. None of them is a ratio
against llama.cpp.

**Instrument.** The 2026-12-05 harness, unchanged except for the goinfer binary and one void term (below): one server
process a cell, a warm-up request never read, then per depth the 2026-12-05 request counts (0.5B and 1.5B: 4 at 128,
3 at 512, 1 at 3,900; phi3-mini: 3, 1, 1; 7B: 3 at 128, 2 at 512; gpt-oss 20B: 3 at 128), one streamed request giving
both the first-token time and the decode rate, a new prefix on every request, greedy, context 4096, 64 tokens out.
goinfer at its default width (32 workers) with the product's default flags plus the harness's `-backend cpu -ctx 4096`
(the harness also passes `-quant int4` to the three Qwens, which is the default); llama.cpp at its default (16 threads)
with `-ngl 0`. The GPU hidden from both (`CUDA_VISIBLE_DEVICES=-1`).

**Window.** The 20 comparison cells only: five models (1.5B, 0.5B, phi3-mini, 7B, gpt-oss 20B, in that order) × two
engines × two passes, pass 2 in the reverse engine order. **No profile pass.** Boost off (3.3 GHz ceiling) for the whole
window, under the exclusive timing lock. Expected wall time: about 25 to 30 minutes (the 2026-12-05 window's 20 cells
took 22.5 minutes), plus 1 to 3 minutes for each void cell's re-run.

**Metric and bands, exactly as 2026-12-05 graded them** (its `grade.py`, run unchanged with this window's cells as new
and the 2026-12-05 window's cells as old). In each pass, each engine's median over a row's requests; r is goinfer's
speed ÷ llama.cpp's in the same pass (first token: llama.cpp's time ÷ goinfer's; decode: goinfer's tokens a second ÷
llama.cpp's); a row's r is the mean of its two passes. First rule that holds: **AMBIGUOUS** if either engine's two
passes differ by more than 5%; **AHEAD** if both passes' r are above 1.03; **BEHIND** if both are below 0.97; **LEVEL**
if both lie in 0.97 to 1.03; otherwise AMBIGUOUS. A decode row with a reply shorter than 32 tokens is dropped.
gpt-oss 20B's first token is reported, not graded (as on 2026-12-05). 23 graded rows.

**Movement against 2026-12-05.** Reported row by row beside the 2026-12-05 r, with goinfer's own speed new ÷ old and
llama.cpp's own speed new ÷ old (the grader's columns). Described, not graded: a goinfer move inside 0.97 to 1.03 is
called unchanged; a llama.cpp move outside 0.97 to 1.03 flags the row as cross-session drift on the peer's side, and the
same-pass r is still the reading.

**Void rule.** A cell is void, re-run once at the end of the window, listed, and never averaged in, when: the box is not
quiet at its start within 5 minutes (CPU idle under 97% or the 1-minute load average over 8.0, half the 16 cores);
**MemAvailable at its start is under that model and engine's 2026-12-05 peak plus 2 GiB** (the heavy-load rule's memory
term, the one addition to the harness); boost does not read 0 at its start and its end; the median clock of its busy
ticks while reading a prompt or while decoding is under 2.8 GHz; the server is on the GPU; or the server swapped
(its own VmSwap above 0; system swap is recorded, never a void). A row whose cell and re-run are both void is reported as
not measured. A load the fit or swap guard refuses is reported as refused.

**What the release notes say, by outcome.**

- **Every graded row BEHIND (as on 2026-12-05):** "On an x86 CPU (AMD Ryzen 9 5900XT, boost off), goinfer v0.27.0
  reaches X to Y× llama.cpp's speed to the first token and A to B× in decode on the graded rows (2026-12-05:
  0.50 to 0.72× and 0.60 to 0.90×)", with the row-by-row table beside 2026-12-05's r.
- **Some rows LEVEL or AHEAD:** the same sentence, with those rows named and their r given; LEVEL is said as "level
  with", never "faster".
- **AMBIGUOUS rows:** their r is given and called inside the run's spread; they are not counted toward either end of a
  range claim.
- **Void, not measured or refused rows:** named as such, left out of the range.

## Setup

- **Machine:** AMD Ryzen 9 5900XT (16 cores, 32 threads), 62 GiB RAM, Linux 7.3 (Fedora 44 base). Governor
  `powersave`, `scaling_max_freq` 3,301,000 kHz. **CPU boost off from 16:24 PST** (the boost file read 0 at 16:24:08)
  through the whole window. When this record was written (16:52 PST) boost still read 0, with the request to restore it
  posted. The GPU (RTX 2070 SUPER) was hidden from both engines, and every cell checked that its server held no GPU
  context.
- **Date and window:** 2026-12-11, 16:24 to 16:44 PST (19.9 minutes for 20 cells), under the exclusive timing lock. The
  release gate queue on the same box was empty, with its runner idle, from about 16:09 PST; the driver confirmed it at 16:14. Between 16:14 and 16:15, the build and one load of each model
  (see "Prep") ran under the shared lock, before boost was switched.
- **Thermal note:** the harness reads the clock 4 times a second on every busy CPU. Each cell's median clock was 3.22 to
  3.28 GHz while reading a prompt and while decoding, the same as on 2026-12-05 (3.27 GHz medians). Single ticks went as
  low as 1.01 GHz in goinfer's phi3-mini prompt phase and 1.44 GHz in its 7B one; those cells' medians stayed at 3.23 to
  3.28 GHz. The CPU
  package read 41 °C at idle seven minutes after the window.
- **goinfer:** `a932c0499` (`vcs.modified=false`), aikit **v2.2.1**, built `CGO_ENABLED=1`, `GOAMD64=v1`, no build tags
  (`serve-a932c0499.buildinfo`). On 2026-12-05 it was `8afb553bc` with aikit v1.88.0.
- **llama.cpp:** the same build as 2026-12-05, not rebuilt: `--version` prints `0.7.0-dev (build 988, commit a37cc46)`,
  built with GNU 16.2.1. The source tree has no changed tracked files. The server binary and all eight llama.cpp shared
  libraries it loads carry modification times of 2026-09-04 and 2026-11-11, before the 2026-12-05 run, so they are the
  files that run used. Their sha256 sums are in `llamacpp-identity.txt` (`llama-server` `c62421a4…`,
  `libggml-cpu.so.0.27.0` `4f97d2c9…`).
- **Checkpoints, local NVMe** (the models directory on the box's NVMe disk, never the archive disk): Qwen2.5-Coder-0.5B,
  Qwen2.5-Coder-1.5B and Qwen2.5-7B-Instruct at Q4_K_M, Phi-3-mini-4k-instruct-q4, gpt-oss-20b MXFP4. llama.cpp reads the
  GGUFs. goinfer reads its v19 `.giw` bundles of the same GGUFs: int4 for the Qwens and gpt-oss (the 0.5B's with the int4
  head table), and q4k for phi3-mini, which the binary picks by itself. The candidate reads bundle format v19, and the
  7B's and gpt-oss's bundles existed only at v18, so the prep loads wrote them (5 s and 19 s, at 16:14 PST) before any
  cell ran.
- **What changed in goinfer's defaults since 2026-12-05, read from each model's load banner** (`banners/`):
  - **The KV cache under `--kv auto`** is now **f16** for the three Qwens and phi3-mini ("requested auto: auto is f16 on
    the CPU for this family"). On 2026-12-05 every model's banner read "KV f32 (requested f32)". gpt-oss is still f32
    under auto. The KV needed for a 4,096-token window halved (phi3-mini: 3.02 to 1.50 GiB; the 1.5B: 0.22 to 0.11 GiB).
  - **The conversation cache** ("session reuse: on (4 conversations kept prefilled)") is unchanged. The harness puts a
    new prefix on every request, so no cell reuses a prefill.
  - The quant, the head table, the decode path and the batching line read the same as on 2026-12-05 for every model.
- **Attention workers, read from the code** (no load banner prints them). The x86 prefill attention cap is 16 at both
  commits (`internal/runtime/cpuengine/cpu_tuning_other.go:prefillAttnWorkersMax`). What changed is how the work is
  handed out under that cap:
  - Prefill attention now hands out (query head, row tile) units ([PF8c](../pf8c-prefill-attn-units-2026-12-09/README.md)),
    so a model's head count no longer limits the workers. On 2026-12-05 it ran one head a worker, which is 12 workers
    on the 1.5B.
  - The row operations, and since PF8g the K/V row writes, go through the same fan-out
    ([PF8d](../pf8d-prefill-row-fanout-2026-12-09/README.md), [PF8g](../pf8g-prefill-kv-write-fanout-2026-12-09/README.md)).
    Their cap is 16 (`activationFanoutWorkersMax`); 2026-12-05's activation fan-out was capped at 6.
  - The grouped attention kernels are on for x86 (`AttnGroupedKernels`).
  - aikit added AVX2 kernels for the fused attention tile ([record](../pf-avx2-fused-attn-kernels-2026-12-09/README.md))
    and the four-row Q6_K prompt tile (v1.90.0).

  goinfer's median busy CPUs while reading a prompt rose from 14.6 to 24.8 on 2026-12-05's rows to 19.7 to 27.8 now
  (`grade.txt`). This run does not attribute the change among these items.
- **Fit check:** before the window, each model was loaded once with the exact command its cells run (`banner.py`). All
  five came up, with a fit plan of 0.05 to 1.50 GiB of KV against a 40 GiB budget. Nothing was refused.

## Results

r is goinfer's speed ÷ llama.cpp's in the same pass; above 1, goinfer is faster. Each row lists both passes' r. The
verdicts use 2026-12-05's bands. The "goinfer now ÷ 12-05" and "llama.cpp now ÷ 12-05" columns compare raw speeds across
the two sessions, so they describe the movement and are not ratios. Every row: boost off, 3.27 GHz median clock, goinfer
32 workers, llama.cpp 16 threads, Q4_K_M (phi3-mini q4), checkpoint on local NVMe.

**Time to the first token**

| model | prompt | goinfer | llama.cpp | r 12-05 → now (passes now) | verdict | goinfer now ÷ 12-05 | llama.cpp now ÷ 12-05 |
|---|---:|---:|---:|---|---|---:|---:|
| 0.5B | 128 | 173 ms | 135 ms | 0.59 → 0.78 (0.778, 0.779) | behind | 1.32× | 1.00× |
| 0.5B | 512 | 459 ms | 548 ms | 0.72 → 1.20 (1.244, 1.149) | **ambiguous** (goinfer's passes 6.9% apart) | 1.68× | 1.01× |
| 0.5B | 3,900 | 4.33 s | 5.01 s | 0.51 → **1.16** (1.164, 1.151) | **AHEAD** | 2.31× | 1.02× |
| 1.5B | 128 | 466 ms | 290 ms | 0.50 → 0.62 (0.631, 0.615) | behind | 1.23× | 0.99× |
| 1.5B | 512 | 1.36 s | 1.17 s | 0.61 → 0.86 (0.866, 0.858) | behind | 1.41× | 1.00× |
| 1.5B | 3,900 | 11.4 s | 10.5 s | 0.54 → 0.93 (0.917, 0.939) | behind | 1.71× | 0.99× |
| phi3-mini | 128 | 990 ms | 776 ms | 0.65 → 0.78 (0.798, 0.769) | behind | 1.20× | 1.00× |
| phi3-mini | 512 | 3.38 s | 2.78 s | 0.63 → 0.82 (0.831, 0.815) | behind | 1.31× | 1.00× |
| phi3-mini | 3,900 | 31.0 s | 24.5 s | 0.50 → 0.79 (0.774, 0.806) | behind | 1.57× | 1.00× |
| 7B | 128 | 2.02 s | 1.22 s | 0.55 → 0.61 (0.607, 0.604) | behind | 1.10× | 1.01× |
| 7B | 512 | 6.46 s | 5.16 s | 0.68 → 0.80 (0.824, 0.777) | **ambiguous** (goinfer's passes 6.3% apart) | 1.18× | 1.00× |
| gpt-oss 20B | 128 | 2.00 s | 859 ms | 0.44 → 0.43 (0.431, 0.430) | not graded | 1.02× | **1.05×**: llama.cpp drifted |

**Decode, tokens a second**

| model | prompt | goinfer | llama.cpp | r 12-05 → now (passes now) | verdict | goinfer now ÷ 12-05 | llama.cpp now ÷ 12-05 |
|---|---:|---:|---:|---|---|---:|---:|
| 0.5B | 128 | 84.6 | 114.4 | 0.73 → 0.74 (0.746, 0.733) | behind | 1.02× | 1.01× |
| 0.5B | 512 | 78.5 | 109.8 | 0.71 → 0.72 (0.720, 0.711) | behind | 1.03× | 1.02× |
| 0.5B | 3,900 | 58.7 | 79.2 | 0.65 → 0.74 (0.738, 0.745) | behind | 1.15× | 1.01× |
| 1.5B | 128 | 34.9 | 46.1 | 0.74 → 0.76 (0.758, 0.754) | behind | 1.02× | 0.99× |
| 1.5B | 512 | 33.3 | 43.5 | 0.75 → 0.76 (0.770, 0.759) | behind | 1.02× | 1.00× |
| 1.5B | 3,900 | 27.0 | 36.0 | 0.63 → 0.75 (0.751, 0.749) | behind | 1.18× | 0.99× |
| phi3-mini | 128 | 16.0 | 20.0 | 0.75 → 0.80 (0.802, 0.798) | behind | 1.06× | 1.00× |
| phi3-mini | 512 | 15.0 | 18.4 | 0.73 → 0.81 (0.817, 0.812) | behind | 1.12× | 1.00× |
| phi3-mini | 3,900 | 9.8 | 11.5 | 0.60 → 0.85 (0.840, 0.865) | behind | 1.43× | 1.00× |
| 7B | 128 | 10.0 | 11.0 | 0.90 → 0.91 (0.906, 0.909) | behind | 1.01× | 1.00× |
| 7B | 512 | 9.8 | 10.8 | 0.89 → 0.91 (0.910, 0.909) | behind | 1.02× | 1.00× |
| gpt-oss 20B | 128 | 16.4 | 19.1 | 0.86 → 0.86 (0.861, 0.859) | behind | 1.00× | 1.00× |

Verdicts: 20 BEHIND, 1 AHEAD, 2 AMBIGUOUS, 0 LEVEL (2026-12-05: 22 BEHIND, 1 AMBIGUOUS). Every reply was 64 tokens, so
no decode row was dropped.

**Movement.** Every first-token row and every long-prompt decode row moved: goinfer is 1.10 to 2.31× its 2026-12-05
speed to the first token and 1.15 to 1.43× in decode at 3,900 tokens. Decode at 128 and 512 tokens moved 1.00 to 1.03×
(unchanged by the registered description), except phi3-mini's (1.06× and 1.12×). gpt-oss's first token is unchanged
(1.02×). llama.cpp's own speed is within 0.99 to 1.02× of 2026-12-05 on every row but one. That one is gpt-oss's
ungraded first token, at 1.05×: llama.cpp was faster on that row this time, so the same-pass r stands.

**Peak memory**, goinfer (llama.cpp), MiB, the largest of a model's cells (the server and its children's VmHWM): 0.5B
626 (875), 1.5B 1,545 (2,182), phi3-mini **5,988 (5,871)**, 7B 4,401 (8,147), gpt-oss 20B 10,371 (21,701). On
2026-12-05 goinfer read 748, 1,849, **8,657**, 4,626 and 10,391. The phi3-mini drop matches the halved KV (f16 under
auto). No server swapped (VmSwap 0 in every cell).

## Provenance and voids

`cells.md` has every cell: its start and end (PST), CPU idle and the 1-minute load average at its start, MemAvailable,
boost at both ends, the median and lowest clock while reading a prompt and while decoding, busy CPUs, and peak memory.
In summary:

- **No cell was void, and none was re-run.** Every cell read boost 0 at both ends, CPU idle of 97.1 to 100.0% at its
  start, and 59,651 to 59,806 MiB of MemAvailable. The highest memory bar was 23,733 MiB (gpt-oss under llama.cpp:
  2026-12-05's 21,685 MiB peak plus 2 GiB).
- **Load at cell start.** The 1-minute load average at each cell's start was 7.40 to 7.98, except 0.01 for the first.
  That is the harness's own pacing. It starts a cell as soon as the previous cell's load, which is the harness's own work
  (goinfer at up to 28 busy CPUs), decays under its 8.0 limit, and the CPU-idle reading of 99.9% shows nothing else was
  running. The 2026-12-05 window's cells read 7.38 to 8.00 the same way.

## What was not run

- **No profile pass.** 2026-12-05 profiled 12 cells after its comparison; this run is the 20 comparison cells only, so
  it does not say where goinfer's remaining time goes.
- **No Ollama arm.**
- **No boost-on arm.** Every figure is at a 3.3 GHz ceiling.
- **llama.cpp was not rebuilt or updated.**
- **One machine and two passes.** The 7B and gpt-oss have no 3,900-token row, as on 2026-12-05.

## Later runs checked before this one

Two later x86 runs on the same machine sit beside 2026-12-05's in its working directory: KS17 and its second arm. Neither
is an engine comparison:

- **KS17's kill arm** (registered 2026-12-05 18:31 PST) was a one-core in-process microbenchmark at M = 512 of aikit's
  int4 prompt tile against its Q4_K byte tile. Every cell of the Q4_K arm returned no result, so its grader stopped
  without a reading.
- **The second arm** (registered 2026-12-05 21:25 PST) compared an int16 tile with a byte tile on the 1.5B's gate and down
  products, one core, M = 512. It read a median 1.007× and was killed by its own rule.

The 2026-12-09 attention worker-cap re-screen (PF8e) was an in-process A/B and left the cap at 16. No comparison against
llama.cpp ran between 2026-12-05 and this one.

## Files

| file | what it is |
|---|---|
| `peer.py` | The harness, run as `peer.py window`. It is 2026-12-05's file with two changes: the binary path, and the memory void term. Server commands, prompts and the stream parser are imported from the same clean copy of the Python bench_peer.py (scripts directory at commit b70b4a67d) that 2026-12-05 used. |
| `grade.py` | 2026-12-05's grader, byte-identical. `grade.txt` is its output against 2026-12-05's cells. |
| `cells.jsonl.gz` | The raw cells. |
| `cells_table.py` | Made `cells.md` from the raw cells. |
| `prep.sh`, `banner.py` | The build, the llama.cpp identity check and the five banner loads. They produced `prep.log`, `serve-a932c0499.buildinfo`, `llamacpp-identity.txt` and `banners/`. |
| `run.sh` | The unattended driver: wait for the gate queue, prep, the boost request, the window, the restore request, then grading. `driver.log` is its log, and `status.py` wrote its status lines. |
| `window.log` | Every cell as it ran. |

Status-message strings in `run.sh` (and one timing-lock label in it) were reworded after the run to name no machine or
person; nothing measured depends on them. Machine output (the logs, `banners/`, `llamacpp-identity.txt`, `prep.log` and
the build information) is kept as written, including the home-directory paths of the machine it ran on.
