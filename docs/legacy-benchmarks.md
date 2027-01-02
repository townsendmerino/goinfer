# goinfer — legacy benchmarks (retired, superseded and historical rows)

> **Nothing on this page is a current claim.** It is the record of what
> [`benchmarks.md`](benchmarks.md) used to say, kept because this repo's measurements are the
> product: a retraction that deletes its own evidence cannot be audited, and a superseded number
> whose chronology is gone reads as though it was never wrong. Every block below was moved here
> **verbatim** — the first set on **2026-08-31**, a second set on **2026-09-05** (this file was
> `benchmarks-archive.md` until then) — nothing was re-measured, re-derived or edited in either
> move, and the `⚠` boxes each block already carried are part of what is preserved.
>
> **For any current number, go to [`benchmarks.md`](benchmarks.md).** Its §B8 is the anchor for
> goinfer-vs-Ollama greedy CUDA decode; §B4.1, §B5.1, §B6.3 and §B7.1 are the re-anchored
> host↔VRAM, sampled, split-KV and deep-context sections.
>
> **Why each block is here:**
>
> | block | status | superseded by |
> |---|---|---|
> | The 2026-08-25 re-anchor banner | CLOSED 2026-08-31 — no leg still owed a run | the one-line banner on `benchmarks.md` |
> | §B (WebGPU int8 vs native) | **RETIRED** 2026-08-27, withdrawn not corrected | nothing — the rows are gone, not replaced |
> | §B2 (cgo-free CUDA vs Ollama) | historical peer **0.5.7** + the pre-re-anchor **v0.32.5** box | §B8 (decode); the slim §B2 on the live page keeps prefill + the peer-independent results |
> | §B5 (anchored re-measure) + the v0.11.0 qualification | superseded; the qualification was **RETIRED** rather than re-measured | §B5.1 / §B8 |
> | §B6 (split-KV) | superseded | §B6.3 |
> | §B7 (deep context) + its control | superseded | §B7.1 |
> | §B8's WebGPU column and footnote (38 / 41 / 63%) | **RETIRED** 2026-11-23 | `benchmarks.md` §B8.1 |
> | §B8.1's November reading (WebGPU at 45 / 51 / 75% of goinfer's CUDA and 29 / 37% of its Metal at depth 128) | superseded 2026-12-23 | `benchmarks.md` §B8.1 |
> | §B8.1's first-token rows of 2026-12-23 09:32–10:12 PST (WebGPU at 20 / 19 / 24% of CUDA's speed and 20 / 22% of Metal's) | superseded 2026-12-23 | `benchmarks.md` §B8.1 |
> | §B9 (relocated README tables) | **STALE** — peer v0.32.6 on the pre-2026-08-25 stack | §B8 (greedy) and §B5.1 (sampled) |
> | *moved 2026-09-05:* §A — the 2026-08-22 Mac decode table and diagnosis; the 2026-08-02 load re-measure and the v0.5.0-era decode rows; the v0.5.0 relative prefill speedups; the pre-2026-09-01 CPU-prefill record; the Mellum2 MoE-prefill and SigLIP rows | superseded (the first four and the SigLIP row, the last **re-measured 2026-09-08**) / **STALE**, never re-anchored (Mellum2 only) | `benchmarks.md` §A — the 2026-08-24 peer row, the cold-start table, the 2026-09-01 prefill re-anchor, the 2026-09-08 vision-tower re-measure |
> | *moved 2026-09-05:* §B2 total-request-time crossover | computed from the retired pre-re-anchor prefill figure; not re-derived | nothing yet — `benchmarks.md` §B2 says so in place |
> | *moved 2026-09-05:* §B4 — the driver `595.58.03` record (16.98 tok/s @ 38 slots, 2026-08-02) | measured-but-unsafe, not retracted; the configuration is no longer grantable | §B4.1 / §B4.2 |
> | *moved 2026-09-05:* four paragraphs stranded under §B4 on the live page when §B was retired — the resident-serve caveat, the 2026-07-14 WebGPU re-measure, the 7B-int4 footprint bullets, the provenance gap | they were §B's; the serve caveat is also **no longer true** (resident prefix reuse shipped 2026-09-02, `benchmarks.md` §B10) | §B8's backend table; §B10 for warm TTFT |
> | *moved 2026-12-23:* the TL;DR's CUDA and Apple Silicon peer rows, its int8-head note, one-line reading and lane sentences | superseded: older peers (Ollama 0.32.5 to 0.40.22), older drivers, and int4 as the CUDA default | `benchmarks.md` §B16, §B17 and §B18 |
> | *moved 2026-12-27:* the TL;DR's remaining re-anchor chronology, x86 CPU pre-2026-12-19 readings, November prefill comparison sentence and initial ASR reading | superseded when the TL;DR peer table became generated from committed grader records (`docs/benchmarks-tldr.json`) | `benchmarks.md` TL;DR generated table, §B12, §B14, §B16 and §B18 |
> | *moved 2027-01-01:* §B18's CUDA rows of 2026-12-23 and the TL;DR's CUDA rows and sentences | superseded: llama.cpp v1.2.0 and Ollama 0.40.25 | `benchmarks.md` §B19 |
> | *moved 2026-09-05:* the retired entries of the Sources list | provenance for rows that are themselves here | `benchmarks.md` Sources |
>
> **One correction made in the move, and only one.** §B9's own box says it is kept because its
> sampling-configuration table "exists nowhere else". That was true when it was written on
> 2026-08-27 and is **no longer true**: §B5.1 re-measured the sampled configurations on the current
> stack the same day. §B9's text below is left exactly as it stood — this note is the correction,
> so that the block stays a faithful record of what it claimed.
>
> **Durable mechanism findings that live in this file** (superseded *numbers*, but the mechanism
> was not withdrawn and is cited from elsewhere in the docs):
>
> - **§B5** — the per-segment coefficients showing the depth step is a **kernel switch, not depth**,
>   and the note on Ollama's depth behaviour (*do not attribute it to flash attention*).
> - **§B7** — the per-segment µs/KV-position coefficients, and **the deep gap is NOT DRAM
>   bandwidth**, where the alternative is falsified rather than assumed.
> - **§B2** — the prefill-campaign chronology, including the **five successive mis-attributions**
>   of the GEMV gap, each refuted by the next measurement, and the `ncu` finding that settled it.
>   That hygiene note is the most reusable thing in this file.

---

## The re-anchor banner (2026-08-25 → CLOSED 2026-08-31)

> **⚠ RE-ANCHOR PENDING (2026-08-26) — every number measured on the `linux` box is STALE until re-measured.**
> The box's whole OS and driver stack was replaced on **2026-08-25 22:28 PDT** (dnf transactions 96-102,
> a Nobara **43 → 44** upgrade, ~7,100 packages altered), and **2026-08-26 04:44 PDT was the first boot
> on it**. What moved:
>
> | | was (anchor of the rows below) | is |
> |---|---|---|
> | NVIDIA driver | `595.58.03-1.fc43` | **`595.91.07-2.fc44`** (dnf txn 99) |
> | CUDA version reported by the driver | *(not recorded)* | **13.2** |
> | running kernel | `7.0.5-200.nobara.fc43` | **`7.2.0-202.nobara.fc44`** (txn 98) |
> | glibc | fc43 | **`2.43-8.fc44`** |
> | distro | Nobara 43 | **Nobara 44** |
>
> Per this repo's rule, a driver change invalidates comparability and requires a **deliberate
> re-anchor, not a silent carry-forward**. The rows below are therefore kept, dated and marked —
> **not** carried forward as current, and **not** edited to match a new number.
>
> **The scope is wider than the driver.** The decision to re-anchor was taken on the driver bump
> alone (2026-08-25); the transaction log shows it arrived inside a distro major upgrade, so kernel,
> libc and the graphics stack moved with it. Anything that touches CPU-side dispatch, scheduling or
> the loader is in scope too, not only the GPU rows.
>
> **It is also not only a throughput question.** The `cuda/` backend is **driver-JIT**: the driver
> compiles the frozen PTX at load, so this upgrade changed the *compiler*, not just the runtime.
> Bit-identical and parity claims across the bump must be re-verified on their own, ahead of any
> tok/s number.
>
> **Scope — 76 data rows in six anchored sections** (was 78 in seven; §B's 2 were RETIRED
> 2026-08-27, not re-measured): §B2 (6), §B4 (8), §B5 (19), the
> v0.11.0 qualification (2), §B6 (16), §B7 (25). Rows already marked RETIRED or HISTORICAL in §B2
> stay that way — this box does not revive them. **§A** (Apple Silicon CPU) and **§B3** (Metal) are
> measured on the MacBook and are **unaffected**.
>
> **§B7 (deep context) DISCHARGED 2026-08-27** — goinfer unchanged (39.1 vs 39.0 at the
> depth-matched 32000 cell); the peer is 40% slower there, so the improved ratio is the peer
> moving, not a goinfer win. See §B7.1.
>
> **§B5 (sampled + phi3-mini/gemma3-1b) DISCHARGED 2026-08-27** — five of six comparable cells
> improved, three by 8–19%; phi3-mini at temperature 1.0 lost 5.8% and is filed. See §B5.1.
> **That loss is RESOLVED (G26, 2026-08-28): about half of it was the anchor cell's own spread, the
> real effect is −2.6%, the cause is optimistic forward, and it is fixed in `c9a79b4`. See the
> resolution box in §B5.1 — the −5.8% figure should not be quoted forward.**
> The temperature 1.0 cells: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.
>
> **§B4 (26B host↔VRAM) DISCHARGED 2026-08-27** — the throughput did not move (11.42 vs 11.3 at
> the same 16 slots); the grantable slot cap did, 38 → 30. See §B4.1.
>
> **§B6 (split-KV) DISCHARGED 2026-08-27** — re-measured on this stack with a committed harness
> (`scripts/bench_splitkv.py`); the ratios did not move, most cells agreeing to ±0.005. See §B6.3.
>
> **PARTIALLY DISCHARGED, 2026-08-26.** Parity was re-established first (`gate gpu` PASS at
> `a161bd6`: real-model heavy tier green, CUDA graphs bit-exact, **24/24 PTX byte-identical** — the
> driver's new compiler did not move the numerics), and the greedy peer sweep then re-anchored the
> §B2/§B5-style rows into **§B8**. What that run does **not** cover remains STALE and may not be
> quoted as current: ~~**§B** (WebGPU at int8/q8_0 — §B8 is q4_K_M)~~ **— §B was RETIRED 2026-08-27
> rather than re-measured, so the only leg still owing a run is the v0.11.0 qualification.** Each is a separate leg with its own procedure;
> `bench_peer.py` does not produce any of them.
>
> **CLOSED 2026-08-31 — no leg still owes a run.** The v0.11.0 qualification was RETIRED rather
> than re-measured (see its own box), on the same basis §B was: its numbers were §B6/§B7 by
> code-identity, and both are now re-anchored. Every section this banner listed is therefore either
> re-anchored (§B4.1/§B4.2, §B5.1, §B6.3, §B7.1, §B8) or deliberately withdrawn (§B, v0.11.0).
>
> Re-measure with `scripts/bench_peer.py` (peer Ollama v0.32.5 at `~/ollama-0325`, both sides over
> HTTP, interleaved) — **not** `bench_compare.sh`, which by its own design note never drives the
> peer.


---


## §A — superseded and pre-2026-09-01 Apple Silicon CPU records (moved 2026-09-05)

> Everything in this block was on `benchmarks.md` §A until 2026-09-05. The current §A keeps
> the 2026-08-24 peer row, the cold-start/footprint table and the 2026-09-01 prefill re-anchor;
> these are the rows those replaced, plus two Linux rows the re-anchor never scoped.

### The 2026-08-22 peer run and its diagnosis — superseded 2026-08-24

The section's original rig line, as it stood over these rows:


Rig: **Apple M1 Pro** (6P+2E), prequant `.giw` int8, greedy + fixed prompt/seed,
plugged in. Source: `docs/ARCHITECTURE.md` §2 + `docs/completed/perf-campaign.md`, "after the
v0.5.0 perf work." goinfer commit for these: the v0.5.0-era CPU campaign (see
completed/perf-campaign.md). Peers were **not** run on this rig at the time → `—` (use the script).

**Peer run added 2026-08-22** (`docs/measurements/mac-cpu-decode-vs-ollama-2026-08-22.md`,
`bench_peer.py` method, decode-only, GGUF weights verified tensor-identical): ollama/llama.cpp
CPU (native Q4_K_M, its own default 6 threads) vs goinfer CPU at depth 128, same two models —

| model | goinfer int4 (default) | goinfer int8int8 | ollama Q4_K_M | int4 ratio | int8int8 ratio |
|---|---|---|---|---|---|
| 0.5B | 34.5 tok/s | 56.3 tok/s | 109.0 tok/s | 0.32x | 0.52x |
| 1.5B | 17.0 tok/s | 26.7 tok/s | 68.3 tok/s | 0.25x | 0.39x |

Diagnosis: the gap is not thread-count/E-core related (measured — capping goinfer to 6 threads
made no real difference) and only partly a quant-format artifact (int4→int8int8 recovers ~60% by
itself, reproducing a 2026-06-14 aikit finding that W4A8's NEON kernel is compute-bound on its
nibble-unpack). A residual ~2x gap survives even at the closest comparable format; see the
measurement doc for the bandwidth analysis and open questions.

**SUPERSEDED 2026-08-24 — the ranking flipped, do not use the int4/int8int8 ratio above.** The
diagnosis above was correct when written: at that point the int8int8 ratio (0.52x/0.39x) beat the
int4 ratio (0.32x/0.25x) specifically because int8int8's own LM head happened to already run the
fast W8A8 path, while int4's LM head ran a slow weight-only-Q8 path that was, at the time,
undiagnosed — int8int8 wasn't faster because int4 was slow at matmul, it was faster because int4's
*head* was slow and int8int8's wasn't. Once the W4A8 NEON kernel (`docs/completed/task-w4a8-neon-bandwidth.md`,
item-3+4 harness) and the int4-mode LM head (same doc's LM-head follow-up, `embedding()` moved from
weight-only Q8 to full W8A8) both shipped, that asymmetry closed. Provenance: **Apple M1 Pro**,
`bench_peer.py` method, decode-only, greedy, depth 128, quiet box, goinfer commit **`a11c56b`**
(2026-08-24, the LM-head W8A8 default) —

*(The 2026-08-24 table that paragraph introduces, and the guidance that follows it, are current and
stay on `benchmarks.md` §A.)*

### The v0.5.0-era decode rows and the 2026-08-02 under-load re-measure — superseded 2026-08-24

**Re-measured under load 2026-08-02 (`14dfc47`) — consistent with the baseline.** The
table's ~70/~36 remain the headline: they were measured on a clean rig (v0.5.0 campaign).
A spot re-run of `BenchmarkDecode` this pass came back at ~68 (best 69.8) tok/s for 0.5B
and ~34 (best 34.5) for 1.5B (best-of-8 × 2 s, `qwen2.5-coder-{0.5b,1.5b}-instruct-q4_k_m.gguf`
loaded `int8int8`), but that run had the IDE holding ~4 cores (load avg 3.8), so those are a
*lower bound*, not a replacement — landing just under the clean baseline is exactly what a
contended re-run should do. The takeaway is that the ~70/~36 held across both
decode-parallelism-threshold fixes (the M1-Pro int8 crossover was already optimal, so unlike
the Ryzen path it had no room to move; see `tune.go` sweep note); a clean re-measure would be
needed to *revise* the headline. The end-to-end demo row (~57/~26) was **not** re-measured.

| metric (M1 Pro · `.giw` int8 · greedy/fixed seed) | goinfer 0.5B | goinfer 1.5B | peers |
|---|---|---|---|
| decode tok/s — `BenchmarkDecode` (pure forward+sample) | ~70 | ~36 | — |
| decode tok/s — end-to-end demo (incl. UI/stream) | ~57 | ~26 | — |
| cold start → first token | **0.48 s** | **1.23 s** | — |
| resident heap (`phys_footprint`) | **77 MB** | **87 MB** | — |
| install footprint | one static binary, model included | one static binary, model included | — |

*(The cold-start, resident-heap and install-footprint rows of that table are unsuperseded and stay
on `benchmarks.md` §A; the two decode rows are replaced by the 2026-08-24 peer row.)*

### Relative CPU prefill speedups, v0.5.0 — superseded by the 2026-09-01 re-anchor

**Prefill (relative, CPU):** vectorizing prefill attention onto the SIMD path gave
**~3.4× dense prompt prefill** and **~1.7× Gemma 4** (M1 Pro; `CHANGELOG` v0.5.0,
`7fa82c2`/`88b7aaa`).

### The pre-2026-09-01 CPU-prefill record, and the banner that marked it stale

The banner below stood over this block on the live page from 2026-09-01; its change table and the
re-measured rows it introduces are current and stay on `benchmarks.md` §A. What follows the banner
is the record it declared wrong.

> ## ⚠ STALE as of 2026-09-01 — CPU prefill changed four times in one day and this block predates all of it
>
> **Everything below is retained as the record of a state the engine has left.** Four changes
> landed 2026-09-01, none of them reflected in the numbers or the prose here:
>
**THE PROSE BELOW IS NOW FACTUALLY WRONG, not merely dated.** Specifically: *"CPU prefill is
SINGLE-THREADED"*, *"the attention half is serial … attention's heads do not [fan out] — A1's
deferral"*, and *"the process sits at ~100% CPU through a large prefill"*. A1's deferral was
resolved by A3; measured utilization on the same class of run is now **1.67× before the fan-out
and 5.27× after** it, and the profile arms today ran at 250–300% CPU.

"Long prompts on the CPU backend are much slower than the speedup suggests" — the practical
warning below — no longer holds in the form it is written. A 3020-token prompt is 38.9 s, not
334.9 s.

**Everything from here to the end of this block is the pre-2026-09-01 record:**

**Read those as RELATIVE speedups over their own predecessor — they are not a rate, and CPU
prefill is SINGLE-THREADED.** Both facts are compatible and both were true when written; the
second was simply never stated anywhere a reader could see it (added 2026-08-25, queue G16).
Absolute numbers on an M1 Pro (dense 1.5B, `int8int8`, prefill + 1 token): **170 tok 3.3 s
(51.5 tok/s) · 620 tok 19.7 s · 1520 tok 93.2 s · 3020 tok 334.9 s (9.0 tok/s)** — the best-case
rate is the same order as this model's *decode* rate, and it falls as the prompt grows because
the attention half is serial (aikit's weight matmuls do fan out; attention's heads do not — A1's
deferral, `docs/completed/task-attention-decode-cost.md`). On a 6-performance-core box the process sits at
~100% CPU through a large prefill. **Practical consequence:** long prompts on the CPU backend are
much slower than "3.4× faster prefill" suggests — size expectations from the absolute table, not
the speedup. GPU backends do not share this (`PrefillLast` is batched on-device). Sparse-MoE prefill is now batched too — **2.4×** on Mellum2
12B-A2.5B (**3.36 → 8.11 tok/s** at a 1024-token prompt), measured on the RTX-box CPU
(**Ryzen 7 3700X**, `08acc11`, 2026-06-10) — a *different* rig, listed separately so it
isn't conflated with the M1 numbers above. **⚠ STALE (flagged 2026-08-31): measured on the
pre-2026-08-25 stack (Nobara 43) and never scoped by the re-anchor, which covered the peer
comparisons only. The 2.4× is a goinfer-vs-goinfer ratio on one binary, so it is the safer half;
the absolute 3.36 → 8.11 tok/s is not a current rate.**

### The 2026-09-01 peer CPU-prefill row — superseded 2026-09-05

The box that superseded it stands on `benchmarks.md` §A as the current claim; the row it replaced,
and the quant note that went with it, are kept here as they stood.

### AND THE FIRST PEER CPU-PREFILL COMPARISON — 2026-09-01

> **SUPERSEDED 2026-09-05 — CPU prefill is now at parity and past it on the marginal; do not
> quote the 2.98×/1.80× ratios or the int4/int8int8 inversion below.** aikit's S-01
> register-blocked int4 tile landed in v1.34.0. Re-measured on the same box against the same
> Ollama 0.32.5: **1.54× behind at K=512, 0.91× at K=3900 (AHEAD), whole-curve marginal ratio
> 0.86×.** The table below was taken on aikit v1.31.0. It is stale, not wrong — a pre-tile arm
> re-run on 2026-09-05 reproduced it to within 4% (3.10× / 1.81×), which is what makes the new
> row comparable to it. **The QUANT NOTE below is also superseded**: int8int8 no longer beats
> int4 at M>1; the tile removed the unpack repetition that caused that inversion, and int4 now
> wins by 1.10–1.14×. Record: `measurements/cpu-peer-prefill-2026-09-05.md`.


The table above is goinfer-vs-goinfer. Against **Ollama v0.32.5** (same GGUF both sides, Ollama
forced to CPU with `num_gpu: 0`, goinfer at **int4** so the weights match q4_K_M, 4 distinct
prompts per cell, engines interleaved) on the same M1 Pro:

| K | goinfer | Ollama | ratio |
|---|---|---|---|
| 512 | 68.4 tok/s | 203.7 | **2.98×** |
| 1024 | 68.7 | 187.9 | **2.74×** |
| 2048 | 67.6 | 145.4 | **2.15×** |
| 3900 | 61.9 | 111.2 | **1.80×** |

**The gap closes with depth**, and the scaling says why: over 512→3900 goinfer slows 8.35× while
Ollama slows **13.37×**. At the deepest interval the marginal rates are 56.5 vs 87.8 tok/s.

**QUANT NOTE, because the first attempt got it wrong.** These use goinfer at int4 to match the
peer's q4_K_M. A first sweep ran int8int8 — mirroring §A's own table — which is 8-bit against
4-bit and not a peer comparison at all. Re-run weight-matched. The difference is itself worth
knowing: **int8int8 CPU prefill is 25–33% FASTER than int4** (90.7 vs 68.4 tok/s at K=512),
because the W4A8 unpack costs more at M>1 than the halved weight bytes save. §A's absolute table
is int8int8 and this peer table is int4; they are not the same configuration and must not be read
as one series.

### SigLIP vision prefill — SUPERSEDED 2026-09-08

**⚠ SUPERSEDED 2026-09-08 by a current re-measurement — see `benchmarks.md` §A, "Vision tower
CPU prefill."** The row below is retained as the record of what was claimed and is not current.

**Vision prefill (SigLIP, gemma-3-4b-it, 896², 4096 patches):** ~171 s/image on
CPU (compute-bound matmul; int8 is a wash on AVX2 — no VNNI). On `-tags gpu` with
`--backend webgpu` the resident GPU encoder runs the whole tower on-device:
**18.8 s/image** (~9×) on an **RTX 2070 SUPER**, parity cosine 1.000000 vs the CPU
W8A8 encoder (`886c8fd`/`5d7c572`, 2026-06-11). **⚠ STALE (flagged 2026-08-31): also a
pre-2026-08-25 Linux row the re-anchor did not scope — the ~9× is same-binary, the absolute
18.8 s/image is not current.** The attention matmuls were naive f32 at the time this row was
recorded; aikit v1.38.0's fused/head-parallel attention (`docs/multimodal.md` P6a) replaced that
loop, measured flat on CPU wall-clock (see the superseding row) — a tiled GEMM (this row's
original "next lever") was not what shipped, and the GPU-resident 18.8 s figure above is the
still-open lever if CPU-vs-GPU vision throughput becomes the question again.

### Metal prefill (fast f16-MMA path, default ON) — 2026-09-09 — SUPERSEDED 2026-09-18

**⚠ SUPERSEDED 2026-09-18 by a same-session post-M-03/M-04 re-measurement — see
`benchmarks.md` §A, "Metal prefill" (R4 step 0,
[`metal-prefill-ladder-2026-09-18.md`](measurements/metal-prefill-ladder-2026-09-18.md)).** The
row below is retained as the record of what was claimed and is not current; it was already marked
stale in place (N-01) before this move.

goinfer `82b7b8a`, Ollama v0.32.5, M1 Pro 16 GB, `~/models` (internal SSD). Model:
`qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (1.5B int4). Three engines interleaved per cell:
`goinfer_exact` (`--exact-prefill`, sequential per-token), `goinfer` (fast f16-MMA default),
`ollama` (Metal, q4_K_M). n=6 distinct prefixes per cell; medians reported.
`scripts/bench_peer_prefill.py --backend metal --models 1.5B --depths 256,512,1024,2048,3900`.
Record: `goinfer-logs/w2-mac-peer-prefill-20260909-143305.json`.

**TTFT tok/s** (prompt_tokens / wall-clock-TTFT — includes per-request overhead; see below for
overhead-free marginal):

| K | goinfer exact | goinfer fast | fast / exact | Ollama | Ollama / goinfer fast |
|---|---|---|---|---|---|
| 256 | 77.3 | 77.2 | 1.0× | 789.6 | 10.2× |
| 512 | 74.1 | **277.9** | **3.75×** | 924.8 | 3.3× |
| 1024 | 70.4 | **228.6** | **3.25×** | 991.5 | 4.3× |
| 2048 | 63.2 | **172.1** | **2.72×** | 983.5 | 5.7× |
| 3900 | 52.4 | **107.0** | **2.04×** | 942.5 | 8.8× |

K=256 is identical between exact and fast — both use sequential because K=256 is below the
512-token floor (`GOINFER_METAL_FAST_PREFILL_FLOOR=512`; the §3.2 fidelity gate passed at
K=512/1024 and the floor is anchored there). Spread: ≤2% for goinfer_exact and Ollama; 2–14%
for goinfer fast at K=1024/2048 — some thermal variability at the session's middle cells.

**Overhead-free marginal throughput.** Both goinfer arms are superlinear in K (TTFT grows
faster than K), so the global linear fit is invalid — read local interval slopes:

| K interval | goinfer exact (seq.) | goinfer fast | Ollama |
|---|---|---|---|
| 256→512 | 71 tok/s | — ¹ | 1142 tok/s |
| 512→1024 | 67 tok/s | **194 tok/s** | 1073 tok/s |
| 1024→2048 | 57 tok/s | **138 tok/s** | 976 tok/s |
| 2048→3900 | 44 tok/s | **75 tok/s** | 900 tok/s |
| whole-curve fit | 51 tok/s | 106 tok/s ¹ | **953 tok/s** |

¹ The 256→512 interval for goinfer fast is invalid (path switches at the 512 floor, so the
two endpoints are not on the same curve). Whole-curve fit also invalid for both goinfer arms
(negative fitted overhead). Ollama fit is valid (overhead 3 ms, near-flat 900–1142 tok/s).

**Overhead-free marginal ratio: 9× behind Ollama** (whole-curve fits; both arms invalid so
read as a rough orientation — the local intervals above are the honest numbers).

**The O(K²) attention term is the bottleneck.** Ollama's marginal is near-flat (900–1140
tok/s); goinfer's drops 194→75 tok/s from K=512→K=3900. The fast path's GEMM term is weight-
stationary and flat in K; `attention_prefill` is one threadgroup per (row, head) and is
O(K²) — the same structure §2.2 names as the target for L2's fused kernel. The L1 gain
(2–3.75× within goinfer) is real and the default is now ON; the remaining gap vs Ollama is
the attention kernel, not the GEMM.

**SUPERSEDED (N-01, `docs/audit-metal-2026-09-12.md` §0): the last two sentences are false as of
the fused `simdgroup_matrix` attention kernel (default the day after this row, 2026-09-10) and
the 32×32 GEMM tile (M-03, 2026-09-13).** This whole row still measures the PRE-fused exact
attention kernel — the tree's own L2 record
([`prefill-l2-metal-fused-attn-2026-09-09.md`](measurements/prefill-l2-metal-fused-attn-2026-09-09.md))
puts P=3900 at 17.9 s (≈4.3× behind Ollama), not the 8.8× above. And the audit's own arithmetic on
this tree's post-M-03/M-04 numbers finds the OPPOSITE attribution: `gemm_w4f16_store` runs at
~0.73 TFLOPS (≈0.5×3.6 ms/token, now improved by M-03's wider tile) against Ollama's ≥2.4 TFLOPS —
the GEMM, not attention, is the flat term behind at every depth; attention was ≈18% of TTFT at
K=3900 and ≈1.5% at K=256 even before M-04's tiling. A fresh same-session Ollama-interleaved
re-run on this tree (§3.2's own protocol) is still owed — see the audit doc's Program item 9 —
so no new ratio is quoted here; treat every number in this subsection as the pre-fix baseline,
not current.

### Metal greedy decode by KV depth — qwen2.5-coder-1.5b (2026-08-09) — SUPERSEDED 2026-09-18

**⚠ SUPERSEDED 2026-09-18 by a same-session peer-paired re-measurement — see `benchmarks.md`
§B3, "Metal greedy decode by KV depth" (R2 step 0,
[`metal-depth-r2-2026-09-18.md`](measurements/metal-depth-r2-2026-09-18.md)).** The row below is
retained as the record of what was claimed and is not current; it was goinfer-only (no
same-session peer column) and measured the internal `ForwardArgmax` test path rather than the real
serving path (N-03's labelling caveat, `docs/audit-metal-2026-09-12.md`).

The §B3 rows above are a single short-prompt point; this is the depth curve, the Metal analogue of
the CUDA §B6/§B7 sweep, so the Metal side stops being a pre-P6a single number. **Split-KV was never
enabled on Metal** (built, measured a regression, reverted — ollama-chase §A2-Metal), so unlike the
CUDA 0.5B curve these rows carry **no split-KV caveat**: this is the single attention path Metal
ships. Provenance: **Apple M1 Pro**, macOS 26.6.1, **qwen2.5-coder-1.5b W4A8**, greedy decode-only
(the resident `ForwardArgmax` on-device-argmax path, no serving/prompt overhead — isolates the depth
term), KV warmed incrementally, min-of-batches, current binary, 2026-08-09 (`TestZZ_metalDepthBench`,
opt-in `GOINFER_METAL_DEPTH_BENCH=1`). 4000 is near `metalCtxCap=4096`; the top cell is clamped
inside the resident KV.

**Labelling caveat (N-03, `docs/audit-metal-2026-09-12.md`): production greedy decode does NOT
take the `ForwardArgmax` path this curve measures.** `metalResident` has no `ResidentGreedy`
implementation, so `generateInto`'s greedy case runs the same full-logits `ForwardEmbPipe` every
other sampling mode uses and argmaxes host-side — recorded speed-neutral on UMA (the zero-copy
logits view makes the host argmax ~30 µs), so the depth SHAPE below should still be representative
of what serving actually does, but the curve's own framing as "the" greedy decode path is not
accurate to which method production calls.

| depth | goinfer 1.5B (Metal, decode-only) | µs/pos vs previous |
|---|---|---|
| 128  | 62.0 tok/s | — |
| 512  | 47.8 tok/s | +12.46 |
| 2048 | 27.2 tok/s | +10.30 |
| 4000 | 18.2 tok/s | +9.33 |

The per-position term is a **~9–12 µs/pos plateau** — roughly an order of magnitude above the same
model's CUDA coefficients (legacy §B7: +0.55 / +0.99 µs/pos) and far above the peer's ~0.03–0.09. Decode
falls 3.4× over 128→4000 (vs 1.8× on CUDA), i.e. Metal degrades harder at depth. This is the
latency/occupancy-bound attention the half-width KV probe confirmed (plan §P4: q8 costs 88% of full,
so byte reduction is not the lever) plus the absence of split-KV — not a bandwidth wall. The lever is
the occupancy/latency rewrite, not KV-quant; q8 on Metal buys VRAM/reachability, not decode speed.

---

## §B — RETIRED 2026-08-27

### B. GPU residency vs native CUDA, at equal quant

> **⚠ RETIRED (2026-08-27) — both rows are withdrawn, not corrected. This box is retained as the
> record of what was claimed.** What stood here: Qwen2.5-Coder-1.5B int8 vs q8_0 at **111.6 tok/s**
> against Ollama-CUDA **147** (**76%**), and Qwen2.5-7B int4 vs q4 at **51.7 tok/s** *(pre-coalescing)*
> against llama.cpp-CUDA **72.8** (**71%**). Neither is reproducible by this page's current rules and
> neither may be quoted.
>
> **Why withdrawn rather than re-measured.** The decision was taken deliberately after costing the
> alternative. The **7B row is unsalvageable**: its peer figure came from `CHANGELOG.md` v0.5.0 —
> a different engine (llama.cpp), a different session, and no interleaving — so nothing short of a
> full new run could rescue it, and a new run against Ollama would be a different row answering a
> different question. The **1.5B row is repairable but not worth it now**: it needs an int8/q8_0
> pair this repo does not hold (the archive carries only q4_K_M for this model), a WebGPU build, and
> a quant axis in `bench_peer.py`, which hardcodes `-quant int4`. It describes **dense-only**
> residency (`decodeRunnerEligible`) on a path untouched since **2026-06-08** and at the WGSL wall,
> so it covers none of the families added since — Granite, Nemotron, DeepSeek, GLM, Kimi, Gemma 4.
> **If a WebGPU claim is wanted later it should be measured fresh against current assets, not
> repaired.**
>
> The original staleness note follows, because the reasoning in it is what led here.
>
> **⚠ STALE — measured before the 2026-08-25 re-anchor** (driver `595.58.03`, Nobara 43, kernel
> `7.0.5-200.fc43`).
>
> **AND THIS ONE IS NOT A RE-ANCHOR JOB — it is a new measurement.** The other stale sections need
> the same run on a new driver. This section's *method* is one this page has since rejected: its
> peer figures were not measured beside goinfer in the same session (the 7B peer is quoted from
> `CHANGELOG.md` v0.5.0), and cross-session drift on this box is ~3.5%, which is a large fraction
> of the gap being reported. The peers have also moved out from under it — Ollama 0.5.7 (2025-01)
> and llama.cpp as of v0.5.0, against today's Ollama v0.32.5.
>
> **Re-running goinfer alone would not fix it, and would look like it had.** goinfer's side is
> expected to land in the same place: dense WebGPU decode is at the WGSL wall (~90 tok/s int8,
> megakernel inexpressible in WGSL — `docs/completed/task-benchmark-refresh.md`, itself archived
> 2026-09-12 since the wall figure was withdrawn), and nothing since
> 2026-06-08 touches that path. What has actually changed is the *peer*, so the ratio can move
> without goinfer moving at all. Redo it as one same-session interleaved pair at int8/q8_0, or
> retire the section — do not carry the ratio forward.
>
> **Scope, which the README used to omit:** these are dense-Qwen2/Llama **residency** decode rows.
> Residency is dense-only (`decodeRunnerEligible`), so every family added since — Granite,
> Nemotron, DeepSeek, GLM, Kimi, Gemma 4 — is ineligible and is NOT described by this figure.

Rig: **RTX 2070 SUPER / Ryzen 7 3700X**, warm (`ollama ps` 100% GPU), greedy. goinfer
WebGPU residency (`-tags gpu`), bit-exact vs CPU decode on the first tokens. Source &
lab notebook: `docs/completed/gpu-assessment.md` §0.0 (goinfer commit `eaf9a6c`, **2026-06-08**);
final corrected numbers only. The 1.5B row (89.7 / 147 / 61%) is from gpu-assessment;
the **7B row's peer figure (72.8 / 71%) is from `CHANGELOG.md` v0.5.0**, not
gpu-assessment — cited there.

*(Both rows retired 2026-08-27 — see the box above, which preserves the figures.)*

> **These WebGPU rows are int8/q8_0 and are NOT comparable to the cgo-free CUDA rows
> below**, which are 4-bit on both sides. Two different backends, two different quants,
> two different peer measurements — read them as separate experiments, never as a
> before/after of the same thing.


---


### Paragraphs that were stranded under §B4 on the live page (moved 2026-09-05)

When §B was retired on 2026-08-27 these four paragraphs stayed behind under §B4, where they did not
belong: they describe the WebGPU residency rows above. Moved verbatim. Note that the first one is
**no longer true** — GPU-resident models reuse the resident prefix since `3358e6b` (2026-09-02; warm
TTFT 7 ms in `benchmarks.md` §B10) — and is kept only as the record of the trade as it stood.

> **serve caveat (both GPU backends).** GPU-resident models bypass the session cache in
> `cmd/serve` (`7557723`), so they skip prompt-prefix reuse and speculative decode. That
> is a deliberate trade — resident decode is worth far more than the TTFT optimization —
> but it means a resident server re-prefills each request. The numbers above include
> that re-prefill on goinfer's side.

> **Fresh re-measure (2026-07-14, CUDA-spike step 0):** the 1.5B-int8 row is re-measured
> on this 2070 SUPER after the buffer-coalescing win (`f8ef42b`/`5c3777f`) that postdated
> the 89.7 figure — **89.7 → 111.6 tok/s** (best of 6 × 48-tok greedy, resident int8,
> `TestDecodeRealModel_throughput`), closing the native-CUDA gap **61% → 76%**. This is
> the number the CUDA-megakernel-spike GO bar keys off: **≥1.3× = 145 tok/s int8**. The
> 7B-int4 row was not re-measured (also predates coalescing — treat as stale).

- The 7B-int4 row is the *footprint* headline: it **fits and decodes pure-GPU on an
  8 GB card** — the model class that does not fit at int8.
- goinfer-GPU is portable **WebGPU** (cgo quarantined behind `-tags gpu`) measured
  against years-tuned **native CUDA** — 60–70% of the CUDA engines at equal quant is
  the ceiling `gpu-assessment.md` predicted and hit (decode is glue-serialization-
  bound near a WebGPU wall, not bandwidth-bound; see §0.5 there).
- **Provenance gap (disclosed):** the 2026-06-08 source run did not pin the exact
  Ollama / llama.cpp **version**. Treat the ratios as "as-of-2026-06-08"; re-pin peer
  versions on the next run via `scripts/bench_compare.sh`. The checkpoints, quants,
  card, and greedy/warm conditions *are* matched.

---

## §B2 — historical peer rows and the prefill campaign

### B2. cgo-free CUDA (`-tags cuda`) vs Ollama-CUDA — 4-bit both sides

> **⚠ SUPERSEDED for greedy peer rows — measured before the 2026-08-25 re-anchor** (driver
> `595.58.03`, Nobara 43, kernel `7.0.5-200.fc43`). The current anchor is **§B8**, re-measured
> 2026-08-26 on driver 595.91.07 / Nobara 44. What §B8 does **not** cover stays STALE and is not a
> current claim: the sampled (`temp` / `temp+top_p`) rows, and every phi3-mini and gemma3-1b cell —
> that sweep was greedy-only and qwen2.5-coder-only.

> **⚠ RETIRED (2026-08-09) — the 0.5B pair and its 1.78× are withdrawn, not corrected.**
> The two halves were produced by **different methods**: `scripts/bench_compare.sh` measures
> goinfer with **in-process Go benchmarks** and, by its own design note, **never drives the peer**
> ("This script does not run them: their install is yours"), while the peer column came from
> Ollama's HTTP server. The ratio therefore divided a **kernel throughput** by an **end-to-end
> throughput**. Measured server-to-server on 2026-08-09, goinfer's 0.5B at 128 greedy is
> **320.1 tok/s** against Ollama v0.32.5's **269.4**. *The peer half reproduced exactly (268 → 269.4);
> ours did not, because it was never measuring the same thing.* The row previously marked
> `sampling: unrecorded` is **retired** for the same reason — no committed artifact reproduces it.
> Current, fully-provenanced numbers: the README (`### Measured throughput — goinfer` and
> `### Compared with Ollama v0.32.5`). This box is retained as a record of what was claimed.
>
> **⚠ RE-ANCHORED TO CURRENT OLLAMA (2026-08-04). Read this before the historical rows below.**
> The tables further down were measured against **Ollama 0.5.7 (released 2025-01-16)**. Current
> Ollama is **v0.32.5 (2026-07-27)** — ~18 months and a new inference engine + flash attention
> newer. Benchmarking a live claim against an 18-month-old peer is not honest, so §B2 was
> **re-measured against v0.32.5** on the same RTX 2070 SUPER (installed at `~/ollama-0325`, kept
> beside the pinned 0.5.7). The competitive picture changed materially:
>
> | metric (q4_K_M, best of 3, decode-only server-reported · **sampling: unrecorded for the v0.32.5 re-measure**) | goinfer | Ollama 0.5.7 | **Ollama v0.32.5** |
> |---|---|---|---|
> | 0.5B decode | ~476 tok/s | 211 | **268** |
> | 1.5B decode, short ctx | ~221 tok/s | 149 | **186** |
> | 1.5B decode, **2048 ctx** | **157.6 tok/s** (re-measured 2026-08-09; was ~97, then ~133 mid-campaign) | — | **179.2** |
> | 1.5B prefill | ~0.66 ms/tok | ~0.17 | **~0.14** |
>
> **The honest current claims:**
> - **0.5B: goinfer still ~1.7× ahead** (476 vs 268). Tiny-model decode is launch/issue-bound, and
>   the cgo-free path's cheap per-token dispatch is a real, durable edge in that regime.
> - **1.5B short context: PARITY** (~1.19×, not the 1.41× vs 0.5.7). goinfer is marginally ahead; do
>   not call it a win.
> - **1.5B long context (2048): goinfer is BEHIND ~1.41×** (133 vs 188) — its decode still slows with
>   KV depth where current Ollama holds rate, but the deficit narrowed after the fix below. The old
>   §B2 never measured this. *ncu traced the deep-context slowdown to the decode attention's K read
>   (21.96% bytes/sector — uncoalesced, stride-`kvDim`). Wiring the decode M=1 attention to the
>   already-float4-coalesced `attn_batched` kernel (bit-identical to the audited glue `attention` at
>   M=1, `TestAttnBatched_bitIdentical`) recovered 2048-ctx decode **99.5 → 133.5 tok/s (1.34×)** on a
>   same-box A/B (`TestDecodeDepthThroughput`, git-stash A/B), shallow decode unchanged. This shipped
>   after the correction above — a measured improvement, not a rescue: goinfer is still behind the
>   current peer at long context, just by less.*
> - **Prefill: Ollama is ~4–5× faster/token.** The batched-prefill campaign (below) is real
>   *engineering* — bit-identical, crossover 128→320 **against 0.5.7** — but it does **not** make
>   goinfer competitive on prefill against the current peer.
> - **The Ollama crossover collapses ~320 → ~50 tokens** against v0.32.5: with a ~1.19× short-ctx
>   decode edge and ~4–5× slower prefill, goinfer wins total request time only for trivially short
>   prompts. The "wins short/medium prompts" framing was an artifact of the stale peer.
>
> **What is peer-independent and still true** (this is where the release should lead):
> - **cgo-free** (CGO_ENABLED=0, driver-only `ldd` — no libcuda/libnvrtc linked), **portable**,
>   **bit-identical** decode.
> - **The batched-prefill campaign as an absolute engineering result:** real qwen2.5-coder-1.5b
>   **2048-token TTFT 13.1 s → 2.1 s** (6.17× vs the old sequential path) — a measured TTFT win with
>   **no peer involved**, and **bit-identical to sequential prefill** (restored). *History (2026-08-04):
>   the bit-identity claim was briefly FALSE on real models — an **84% token-stream divergence** from a
>   compiler **fma-vs-mul+add contraction** difference between the separately-compiled batched and decode
>   GEMV/RMS kernels (~1 ULP, data-dependent; the old `TestPrefillLast_e2e` missed it because its tiny
>   uniform-magnitude fixture rounds identically). **FIXED:** every float MAC in both paths is now an
>   explicit `__fmaf_rn` intrinsic (no compiler discretion), enforced at build time by
>   `cuda.TestKernelFMALint`. Evidence it's restored: **`TestPrefillDivergenceRate` = 0/50** on the real
>   1.5B (was 42/50), gap byte-identical. Full write-up: `docs/completed/task-batched-prefill-bitidentity.md`.*
> - **§B4's 26B-A4B on an 8 GB card, fully GPU-resident** at 16.98 tok/s. *Re-verified (Task 2): the
>   old "peers fail to load it" claim is FALSE for current Ollama — v0.32.5 loads and runs the same
>   26B via a 42% GPU / 58% CPU-RAM split at ~24.5 tok/s, faster than goinfer here.* The honest,
>   peer-independent claim is narrower: goinfer runs it **fully on the GPU** (experts streamed
>   host→VRAM, not offloaded to CPU) — an architecture distinction, not a capability the peer lacks.
>   *Opt-in: this row needs three environment variables (§B4), none of them the default.*
>
> Everything below this box is a **labeled historical record (vs Ollama 0.5.7, 2025-01-16)**, not a
> current competitive claim.

The `cuda/` backend is a **driver-JIT, CGO_ENABLED=0** path (dlopen `libcuda` via
purego; PTX embedded, no toolkit at build or run time — re-verified by `ldd` at the
commit below showing no `libcuda`/`libnvrtc` linked). It admits an arch only when it
implements every feature that arch needs, else declines to the staged/CPU path
(`decoder/features.go`, the authoritative set). **The numbers below are the dense lane.**
At this commit (`7557723`, 2026-07-16) the backend was dense-only, but MoE (routed +
ungated shared expert) and partial rotary landed the next day (2026-07-17) — `features.go`
now carries `cuda`'s `FeatMoE`/`FeatPartialRotary` plus the full Gemma norm/GeGLU/embed set —
so those lanes are real but **unmeasured here** (still declined: MLA, SSM, the gated shared
expert, YaRN mscale, logit softcap).

Provenance, all rows: **RTX 2070 SUPER**, driver **595.58.03** / Ryzen 7 3700X ·
goinfer commit **`7557723`**, **2026-07-16** · peer **Ollama 0.5.7** · both sides
q4_K_M, warm (`/api/ps` shows `size_vram == size`, 100% GPU), greedy (`temperature:0`),
256-token completions (both hit the cap), **best of 3 warm runs**. **These rows are HISTORICAL (peer Ollama 0.5.7, 2025-01-16); the current-peer numbers are in the re-anchor box above.** (the first run after
load is discarded as a warmup outlier on both sides).

**Method (2026-08-09 re-measurement).** Server-to-server: both engines driven over their own HTTP
server, **client-timed inter-token rate** (decode-only, prefill excluded), **interleaved cell-by-cell
with a server restart between cells**, same WEIGHTS both sides (verified per tensor by
`scripts/gguf_same_weights.py` — a file md5 cannot pass, see §B2's note), sampling sent explicitly to each.
The committed harness is `scripts/bench_peer.py`. *Historical note: the older rows below claimed
"no methodology gap to discount" while goinfer's side came from in-process Go benchmarks — that
claim was false and is withdrawn.*

**Historical method (pre-2026-08-09).** Each engine is driven through
its *own* HTTP server (goinfer `cmd/serve` `/v1/chat/completions`; Ollama
`/api/generate`) and timed by **client wall clock**, so prefill, sampling, detokenize,
JSON, and HTTP are inside *both* numbers. This is the only methodology-symmetric
comparison on this page.

| **HISTORICAL (vs Ollama 0.5.7, 2025-01-16 — see re-anchor box above)** · q4_K_M | goinfer (`-tags cuda`) | Ollama 0.5.7 | goinfer vs 0.5.7 |
|---|---|---|---|
| Qwen2.5-Coder-0.5B | **429.8 tok/s** | **211.1** | **2.04×** |
| Qwen2.5-Coder-1.5B | **210.0 tok/s** | **149.3** | **1.41×** |

- **Conservative cross-check.** Ollama also self-reports a *decode-only* rate
  (`eval_count / eval_duration`, excluding prefill): **216.8** / **153.4** tok/s. Scoring
  goinfer's all-in wall clock against Ollama's prefill-free figure — a bar tilted
  *against* goinfer — still gives **1.98×** / **1.37×**. The ratio is not a
  measurement artifact. (Ollama's wall and decode-only agree within ~3% here, so its
  server overhead is negligible and the two framings barely differ.)
- **⚠ These rows hold only for SHORT prompts — the advantage is prefill-length-bounded.**
  §B2 uses short prompts + 256-token completions, so prefill amortizes away. Ollama **batches**
  prompt processing (measured ~0.17 ms/token, batched cuBLAS), so its total request time is
  nearly flat with prompt length (decode-dominated: ~120–140 tok/s → ~560–600 ms for
  prompt+64). goinfer's resident CUDA **decode** is actually *faster* (~200 tok/s at short
  context), which is the §B2 win — but its prefill cost is what erodes that lead as the prompt
  grows, so there is a crossover length past which goinfer's total time exceeds Ollama's.
- **Batched prefill (`PrefillLast`, `backend/cuda/prefill.go`, 2026-08-03) moved the crossover
  ~128 → ~230 tokens (~1.8×).** The weight-stationary batched W4A8 GEMV replaces the
  sequential **M=1** prefill (one full forward per prompt token) with an M=len pass that reads
  each int4 weight row once per 8-token tile. Measured (real qwen2.5-coder-1.5b, same rig/quant,
  Ollama 0.5.7 `q15`):
  - **TTFT (prefill only), batched vs the old sequential path:** 128 tok **3.46×**, 512 **3.25×**,
    2048 **2.79×** (best at short prompts; the ratio falls as O(M²) attention — paid by both paths
    — grows to dominate).
  - **Total request time (batched prefill + 64 greedy decode):** goinfer 128 tok **450 ms**,
    192 **530 ms**, 256 **623 ms**, 512 **1037 ms**, 2048 **5311 ms**; Ollama ~**560–600 ms**
    flat across 128–628 tok. So goinfer now **wins up to ~230-token prompts** (192: 530 vs ~595;
    256: 623 vs ~600 — the crossover) and loses beyond, vs ~128 before.
  - **Where batched-prefill time goes (`TestPrefillDecomp`, category timers):** at 128 tok GEMV is
    **88%** (attn 8%, glue 4%); at 512, GEMV **73%** / attn 25%; at 2048, attn **56%** / GEMV 43%.
    So GEMV dominates *around the crossover*, and attention (naive O(M²) `attn_batched`) only takes
    over past ~1–2k tokens.
  - **The residual is currently ~1–2.3 ms/prompt-token vs Ollama's ~0.17; attribution (profiled,
    `TestGemvBatchedBandwidth` + `ptxas`, no `ncu` on this box): the GEMV is activation-L2-read-bound,
    NOT compute-bound.** One gate/up GEMV (N=8960, K=1536, M=512) = 4.98 ms = **7.9% of Turing dp4a
    peak**; weight read a trivial **1.4 GB/s**; but activation read runs at **~1.41 TB/s effective**
    (3× the card's 448 GB/s DRAM → saturating L2). Cause: weight-stationary means each of the N
    output-row warps re-reads the whole [M,K] activation — **N×M×K vs the M×K minimum, a factor of
    N (8960×)**. `ptxas` rules out occupancy (43 regs @MT=8 / 61 @MT=32 → 100% on sm_75; MT=64 = 108
    regs → 50%, its regression, **no spill**) and the MT sweep rules out weight-fetch (MT changes
    weight reuse, not the activation re-read → ~6%). **IMMA is refuted: it raises a compute ceiling
    that is 92% unused.** The lever is standard GEMM tiling — stage the [MT,K] activation tile in
    shared memory so it is read once per tile-group, not N times. That is **bit-identical by
    construction** (changes where operands are read, not their accumulation order) — no tolerance
    gate, no IMMA. At long context the separate lever is flash-style attention.
  - **UPDATE — the "activation-L2 traffic" attribution was ALSO wrong; the staging fix refuted it
    (this time the experiment ran before the claim shipped).** Built `gemv_w4a8_staged` (own file,
    bit-identical: `facc` live in registers across all K-chunks, single warp-reduce; staged tile
    padded `[2·KC][MT+1]` to avoid bank conflicts) and measured it. It cut global activation reads
    **8× (7.05 GB → 0.88 GB, gate/up shape)** — exactly as the "N× re-read" model predicted — yet wall
    time moved only **4.98 → 4.2 ms (1.2×)**, 7.9% → 9.3% of dp4a peak. An 8× traffic cut buying ~0
    means the kernel was **not** activation-bandwidth-bound: the 1.41 TB/s figure was the read *rate*
    the compute loop demanded (served fine by L2), not a saturated ceiling. The staged kernel spends
    its 4.2 ms in the compute loop (0.88 GB of global load would be ~0.6 ms alone), so the real bound
    is **the dp4a + one-shared-read-per-MAC compute loop itself — LSU / issue throughput at low
    arithmetic intensity (~4 MACs per activation read)**, not memory. The lever for THAT is arithmetic
    intensity: register-block RN output rows per warp so each activation read feeds RN× the MACs (still
    bit-identical — per-row `facc`, one reduce each). Staging is not wired into the prefill path; the
    kernel + `TestGemvStagedBandwidth` are kept as the reproducible refutation.
  - **RESOLVED by ncu (once the profiler was installed) — L1TEX-latency-bound, and a coalescing fix
    landed.** The profile on the real 4.4 ms kernel: DRAM 1.7%, L2 6%, Compute 46%, but No Eligible 71%,
    IPC 1.07/4, ~11 cyc/instr stalled on an L1TEX scoreboard dependency — latency-bound on L1TEX, not
    compute/DRAM/issue. Root cause named directly: **49.99% bytes-per-sector on global loads** — the
    activation pair `a[2·wi], a[2·wi+1]` was two stride-2 loads, so adjacent lanes read words 2 apart and
    only 16 of 32 sector bytes were used. **Fix (bit-identical, shipped): load the pair as one `int2`** →
    98% bytes/sector, L1TEX 93% → 65%, **4.98 → 4.41 ms (~13%)**. Modest because the bound only *moved*:
    L1TEX latency is now *exposed* rather than throughput-saturated (17.8 cyc/instr, no unit maxed) — too
    few eligible warps to hide the now-efficient loads. The next lever the profile justifies is
    arithmetic intensity: register-block RN output rows per warp (a latency fix, still bit-identical),
    *not* activation-staging (built, refuted) and *not* IMMA (compute ceiling 92% unused).
  - **Note on this report's own hygiene — the gap was mis-attributed FIVE times, each refuted by the
    next measurement, four of them by me before the profiler existed:** (1) *~23× weight-amortization
    ceiling* (MT sweep: ~6%), (2) *needs IMMA* (7.9% of dp4a peak), (3) *activation-L2-bandwidth-bound*
    (staging kernel: 8× traffic cut, 1.2× time), (4) *issue-bound on a fat SASS mix* (ncu: 22.78% issue
    slots — not issue-bound), before (5) the hardware-stated answer: L1TEX latency from uncoalesced
    loads. Every inferred mechanism — including a profiled-looking 1.41 TB/s and an 8-instruction SASS
    count — read as a measurement and was wrong; only `ncu`'s Scheduler/Warp-State sections settled it.
    The specific error in (3) is worth keeping: a *demanded* read rate exceeding DRAM proves the reads
    are cache-served, **not** that the cache is saturated — that inference was mine and it looked like
    data. And the precise form of the (4) failure, different from the earlier three: an instruction-mix
    histogram bounds throughput **from above** — it cannot establish that you are *at* that bound. Only
    stall and eligibility data can. The pattern to watch is the *speed of attribution*: pull the lever
    and move the time, or profile the unit directly; do not record a mechanism as a bound.
  - **RN-blocking landed (the second profile-justified lever).** With the load coalesced, the kernel was
    still L1TEX-latency-bound (17.8 cyc/instr, 100% occupancy — more warps can't help), so the lever is
    fewer loads per MAC. `gemv_w4a8_rn` (own file) computes RN output rows per warp, reusing each `int2`
    load across all RN rows → RN× fewer L1TEX loads; bit-identical (per-row `facc`, one reduce each).
    The unroll-depth proxy first was inconclusive — forcing unroll on the runtime loop wrecks the
    compiler's already-optimal schedule — so RN was tested directly. Sweep knee **RN=2/MT=16, 64 regs,
    100% occupancy, 4.41 → 3.38 ms (1.30×)**; RN·MT>64 spills occupancy and regresses. ncu confirms the
    bound moved: scoreboard stall **17.8 → 7.5 cyc/instr**, Compute 46 → 54%, L1TEX 93 → 67%. Wired into
    `PrefillLast`; gates green (GEMV bit-identical, KV all layers×rows, 64-token decode byte-identical).
  - **Cumulative GEMV lever stack and the moved crossover.** MT (~6%) + coalescing (~13%) + RN (~30%) ≈
    **1.5×** on the gate/up GEMV (4.98 → 3.38 ms). End-to-end on real qwen2.5-coder-1.5b: **TTFT vs
    sequential 128 5.27× / 512 4.43× / 2048 3.33×** (was 3.46/3.25/2.79); total request time (prefill +
    64 decode) 128 **399 ms**, 256 **527**, 320 **600**; **Ollama crossover ~230 → ~320 tokens**
    (~128 before any of this work). goinfer now wins total time up to ~320-token prompts.
  - **Attention lever (float4 coalescing) — the long-context win.** `attn_batched` was profiled
    (ncu, 1.5B, M=2048) as **L1TEX-throughput-saturated (98.86%)**, DRAM idle, Compute 11.5%, with global
    K/V loads at **21.96% bytes/sector** (the QK pass splits threads over keys → stride-`kvDim`
    uncoalesced) — genuinely traffic-bound, *not* the A-staging trap. `float4`-ing the K/Q read (four
    adds kept separate → bit-identical, the GEMV `int2` lesson) → bytes/sector 66.32%, **isolated
    attn_batched 92 → 29.9 ms (3.1×)**, Compute 11.5 → 23%. End-to-end (`TestPrefillDecomp`): attention
    128 11.4 → **4.2 ms**, 512 164 → **53 ms**, 2048 2605 → **820 ms** (~3.2×); attention's share of
    prefill at 2048 dropped **66.9% → 38.9%**. **TTFT vs sequential jumped at long context: 128 5.78× /
    512 5.80× / 2048 6.17×** (was 5.27/4.43/3.33 with the GEMV stack alone). Total prefill at 2048
    3.9 → 2.1 s. The **crossover stays ~320** — it lives at short prompts where attention is ~5% and the
    GEMV dominates, so this lever doesn't move it (it is a long-context lever). Gates green (attn
    bit-identical + e2e byte-identical decode).
    - **Decode reuse (later, Task 3):** the same coalesced `attn_batched` at **M=1** is bit-identical
      to the glue `attention` (`TestAttnBatched_bitIdentical`), so the *decode* attention was wired to
      it too (`resident.go`, guarded by `prefillReady`, glue is the fallback). ncu had traced the
      long-context *decode* slowdown to the same 21.96%-bytes/sector K read; the swap recovered
      2048-ctx decode **99.5 → 133.5 tok/s (1.34×)** same-box A/B (`TestDecodeDepthThroughput`),
      shallow decode unchanged, glue.ptx untouched. See the §B2 long-context bullet.
  - **Attention residual (the next build, not yet done): L1TEX still 99.51% saturated after float4** —
    coalescing fixed the *waste per read*, but the **O(M²) redundant re-reads** remain (each K/V read ~M
    times, L1-served — DRAM idle). Only **query-tiling** (share a staged K/V tile across a query block)
    removes it, the bit-identical query-tiled + 2-pass-recompute design in `docs/completed/task-prefill-attention.md`.
    Design constraint surfaced by the profile: attention()'s exact float-sum order fixes the blockDim=128
    reduction tree and thread→key map, forcing Bk=128 key tiles that strain the 64 KB shared budget at
    hd=128/256 — the 2-pass-recompute (no materialized scores) is how it fits.
  - **The ceiling, stated plainly: kernel tuning will not close the gap at 2048-token prompts.** Two
    reasons, both structural. (a) Attention is still ~39% of prefill at 2048 and the query-tiling lever
    above is bounded by L1TEX/shared, not free. (b) The GEMV residual is the **tensor-core gap**: Compute
    is 54% of the *dp4a* peak, and dp4a is ~1/3 of Turing IMMA — perfect latency hiding buys ~another
    1.85× to the dp4a ceiling, but the ceiling itself is dp4a, not IMMA. Closing that needs the
    tensor-core GEMM in `docs/completed/task-rotation-perrow-imma.md`, which reorders the group-scaled cross-group
    float sum and so cannot be bit-identical — **scoped and unfunded**. An architectural consequence of
    the cgo-free, bit-identical thesis: a **stated trade, not a deficiency**. (Against the current peer
    v0.32.5 the total-time crossover is short — see the re-anchor box at the top of §B2; goinfer stays
    behind Ollama on raw prefill throughput at long context.)
  - Gates: `backend/cuda/prefill_e2e_test.go` (KV bit-identical all layers×rows + logits + 64-token
    byte-identical decode, real windowed Mistral); `TestPrefillTTFT` / `TestPrefillCrossover` /
    `TestPrefillDecomp` (heavy) reproduce the numbers above. The rows in the §B2 table are
    **not edited**.
- **Correctness is gated, not assumed.** CUDA decode is held to the repo's own 3%
  near-tie parity rule against the CPU path on a real q4_k_m checkpoint (9/10 exact
  argmax, 0 hard fails) — the speed is only meaningful because the tokens match.
- **Why the 0.5B ratio is bigger:** small-model decode is launch/issue-bound, and the
  cgo-free path's per-token dispatch is cheap (measured executor tax **15.3 µs**/token).
  The advantage narrows as the model grows and work becomes bandwidth-bound.
- **7B — now MEASURED (`TestB2DenseFlagship`, qwen2.5-7B int4 resident, best-of-3 vs pinned
  Ollama 0.5.7), and the narrowing is confirmed.** Decode tok/s goinfer **70 / 62 / 43** vs
  Ollama **64 / 56 / 38** at 128/512/2048 — still faster, but only **~10%** (both bandwidth-bound
  near peak, so goinfer's dispatch edge no longer dominates). And goinfer **loses all-in at every
  length**: its prefill is ~2.6–3.5 ms/token vs Ollama's ~0.5 (batched cuBLAS), a 5–7× per-token
  penalty the ~10% decode edge cannot cover, so the **crossover for the 7B is below 128 tokens**.
  So the honest headline: goinfer's total-time advantage is a **small-model** phenomenon (real and
  large at 0.5–1.5B, crossover ~320 at 1.5B; decode-only and small by 7B). Publish the 0.5B/1.5B
  rows as the win; publish the 7B as the size-trend, not as a headline.
- **Scope, stated plainly:** these are dense-lane numbers (0.5B/1.5B dense) — a real-speed
  claim about the dense lane, **not** a coverage claim. Coverage is `decoder/features.go`,
  which since 2026-07-17 grants `cuda` MoE (routed + ungated shared) + partial rotary + the
  Gemma set; MoE-resident speed is unmeasured. (Earlier drafts of this bullet said "dense
  architectures only / No MoE" — stale as of 2026-07-17.)


---


### Consequence for total request time — pre-re-anchor derivation (moved 2026-09-05)

This paragraph stood in `benchmarks.md` §B2 with its own ⚠, and is moved here as it stood; the
crossover token counts have not been recomputed against the 2026-09-01 prefill sweep.

**Consequence for total request time** — ⚠ the paragraph below is computed from the RETIRED
pre-re-anchor prefill figure and its crossover numbers have not been recomputed against the
2026-09-01 sweep. The direction survives (a decode edge cannot cover a per-token prefill deficit at
depth) but the specific token counts should be treated as stale until re-derived, and the re-anchor
moves them in goinfer's favour at the short end. On the same pre-re-anchor stack: with a small short-context
decode edge and ~4–5× slower prefill, goinfer wins *total* time only up to **~320-token prompts**
at 1.5B (~128 before the batched-prefill campaign, ~230 mid-campaign). Past that Ollama wins. At 7B
the crossover is **below 128 tokens** — the ~10% decode edge there cannot cover a 5–7× per-token
prefill penalty. **goinfer's total-time advantage is a small-model, short-prompt phenomenon.**

---

## §B4 — the driver `595.58.03` record (moved 2026-09-05)

### B4. Host↔VRAM MoE streaming — a 26B that does not fit the card (cgo-free CUDA)

> The architecture description, the retraction of the "peers fail to load it" claim and the
> durable mechanism bullets stay on `benchmarks.md` §B4; §B4.1 and §B4.2 there are current. This is
> the 2026-08-02 record on driver `595.58.03` — **16.98 tok/s @ 38 slots** — which §B4.2 classifies
> as *measured-but-unsafe, not retracted*: the configuration is no longer grantable on the current
> stack. The banner that stood over it from 2026-08-27 is kept first.

> **RE-ANCHORED 2026-08-27 on driver `595.91.07` / Nobara 44 — see §B4.1 below.** The throughput did
> not move: at the same 16 slots/layer this stack measures **11.42 tok/s** against the 11.3 recorded
> here, and the hit rate is identical at 57.3%. What DID move is what the card will grant — the same
> `GOINFER_MOE_CACHE_SLOTS=48` request now caps to **30** slots where it once reached 38, so the
> **16.98 tok/s @ 38 figure below is not reproducible on this stack because that configuration is no
> longer grantable**, not because the path got slower. The rows below are kept as the
> `595.58.03` record they are.

| RTX 2070 SUPER · 8 GB · driver 595.58.03 · 2026-08-02 | value |
| --- | --- |
| model | Gemma 4 **26B-A4B**, int4 (128 experts, top-8, 30 layers) — experts ~11.4 GB, **does not fit 8 GB** |
| decode | **16.98 tok/s** (64-tok greedy, capture-free, synchronous H2D) — *see the reproducibility note below; not currently reproducible on this card* |
| expert cache | 38 slots/layer (auto-capped from 48 to measured free VRAM), **81.6% hit rate over the whole run** (17816 / 4024) — the steady-state decode figure is higher, **89.1%**, because this one includes the cold-cache fill (see §"production-config decomposition", `docs/completed/task-moe-streaming.md`) |
| **configuration (required — not the default)** | `GOINFER_MOE_CACHE_EXPERTS=1` (host→VRAM expert streaming) + `GOINFER_MOE_CACHE_SLOTS=48` (auto-caps to 38). Omitting the second leaves the cache at its `topK` default — fresh-load per token, ~5 tok/s, not 17. *(`GOINFER_GEMMA4_RESIDENT=1` was also required when this was measured; Gemma-4 residency became unconditional in `a5ebb35` and the variable is now inert.)* |
| resident VRAM | ~1.3 GB core + ~3.8 GB slots + KV — the 11.4 GB of experts live in host RAM |
| coherence | greedy through the real chat template: distinct-trigram 0.818, *"…**Paris**… the Eiffel Tower, the Louvre Museum… **Gastronomy:**"* |
| peers | **Ollama v0.32.5: loads + runs** via 42% GPU / 58% CPU-RAM split, **~24.5 tok/s** (faster than goinfer here) — the old "fail to load" claim was outdated and is retracted |
| commit | `backend/cuda/gemma4_26b_cache_test.go` (`GOINFER_HEAVY_TESTS=1`), host↔VRAM track through `2f51449` |

- The number is a **floor**: synchronous H2D with no async overlap yet, and it still clears
  fieldfare's 5.1–6.3 tok/s on its own 8 GB M2 Air (the closest analogue either project has —
  *different silicon, so a floor in the peer's constrained regime, not a comparison row*).
- **REPRODUCIBILITY (2026-08-12).** This row is **not currently reproducible on the same card**. It
  was measured at 38 slots/layer, which requires materially more free VRAM than the 26B gates now
  observe; at the free VRAM they see, the cap lands at **34 slots, and 34 fails outright** with
  `CUDA_ERROR_OUT_OF_MEMORY` at the first forward (both real-26B gates, plus a direct sweep — 30
  runs, 34 does not). The measurement was real; the configuration was narrow, running with roughly
  the forward's own demand left over. Why the cap can choose a value that allocates and then cannot
  launch is an open defect (A1, `docs/QUEUE.md`). Until it resolves, the README recommends the
  highest **measured-safe** value (30) rather than a computed one, and this row should be read as a
  ceiling reached once, not a configuration to aim at.
- **Reproducing this row needs three environment variables** (listed in the table above); a default
  build runs this model on CPU. The three hit-rate figures in the docs are three different
  measurements, not a disagreement: **77.5%** is 32 slots whole-run, **81.6%** is 38 slots whole-run
  (same 21840 expert reads, more slots), and **89.1%** is 38 slots *steady-state decode only*,
  which excludes the cold-cache fill. Quote the basis with the number.
- **Which number to quote: 16.98 tok/s** (capture-free, the headline). The **4.98 tok/s** that also
  appears in `docs/completed/task-moe-streaming.md` is the `GOINFER_G4_CAPTURE` readback / fresh-load
  (`nSlots=topK`, no reuse) FLOOR — informative, not the benchmark. Don't cite 4.98 as the rate.

---

## §B5 — superseded, plus the RETIRED v0.11.0 qualification

## B5 — Anchored re-measure, 2026-08-09 (goinfer `686c9f8` vs Ollama v0.32.6)

> **⚠ SUPERSEDED for greedy peer rows — measured before the 2026-08-25 re-anchor** (driver
> `595.58.03`, Nobara 43, kernel `7.0.5-200.fc43`). The current anchor is **§B8**, re-measured
> 2026-08-26 on driver 595.91.07 / Nobara 44. What §B8 does **not** cover stays STALE and is not a
> current claim: the sampled (`temp` / `temp+top_p`) rows, and every phi3-mini and gemma3-1b cell —
> that sweep was greedy-only and qwen2.5-coder-only.
>
> **RE-ANCHORED 2026-08-27 — see §B5.1 below.** Those rows are now re-measured on driver
> `595.91.07` / Nobara 44. The sampled paths moved, mostly upward: **+19.4%** on the 0.5B at
> `temp+top_p`, +8–9% on the 0.5B and gemma3-1b elsewhere, against an Ollama side that did not
> move. One went the other way and is recorded rather than explained: **phi3-mini at
> `temperature 1.0` lost 5.8%**. The rows below stay as the `595.58.03` / v0.32.6 record they are.
> The temperature 1.0 cells: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.

One binary for every cell. Supersedes the sampled rows in the README's G11 section; the older rows
elsewhere on this page keep their own binary and peer version and are NOT updated in place.

**Provenance, every row below:** goinfer **`686c9f8`** · peer **Ollama v0.32.6** with
**`OLLAMA_FLASH_ATTENTION:false`** (its default — not overridden), `num_ctx` set explicitly per cell
and **verified via the `ollama ps` CONTEXT column** (all 10 peer cells: observed == requested,
`100% GPU`) · RTX 2070 SUPER, driver **595.58.03** · qwen2.5-coder / phi3-mini / gemma3-1b at
**q4_K_M**, same weights both sides (per-tensor verified; a file md5 cannot pass) · **2026-08-09** · **decode-only, prefill excluded**
(inter-token rate timed client-side from the first streamed token) · servers restarted per cell,
interleaved · ≥8 completions per run, 2 runs per cell, spread shown · sampling sent explicitly.

**Controls.** goinfer greedy@128 measured 318.9 against 320.1 on the pre-P1 binary, and Ollama
greedy@128 measured 269.4 against 269.4 on v0.32.5 — so neither the goinfer sampling work (P1/P2b)
nor the peer version bump moved the greedy path, and the sampled deltas below are attributable.

### Sampled configurations, 128 context

| model (vocab) | config | goinfer | Ollama v0.32.6 | verdict |
|---|---|---|---|---|
| phi3-mini (32k) ᵈ | temp-only | 116.6 ±0.5 | 125.6 ±0.2 | Ollama 1.08× |
| phi3-mini (32k) ᵈ | temp+top_p 0.95 | 99.4 ±0.6 | 121.4 ±0.3 | Ollama 1.22× |
| qwen2.5-coder-0.5b (152k) | temp-only | 219.2 ±1.1 | 269.0 ±0.9 | Ollama 1.23× |
| qwen2.5-coder-0.5b (152k) | temp+top_p 0.95 | 190.3 ±1.6 | 266.2 ±0.3 | Ollama 1.40× |
| gemma3-1b (262k) ᵈ | temp-only | 131.7 ±6.1 ᵉ | 149.1 ±0.5 | Ollama 1.13× |
| gemma3-1b (262k) ᵈ | temp+top_p 0.95 | 115.2 ±2.3 | 149.6 ±0.4 | Ollama 1.30× |

The three temp-only rows: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.

ᵈ **The phi3-mini and gemma3-1b rows were RE-MEASURED on 2026-08-09 and supersede the originals**
(goinfer `ca29d6c`, Ollama v0.32.6, 5 runs × 8 completions, both engines **interleaved in one
session**). The qwen2.5-coder rows are unchanged — they came from the main harness, which already
interleaved.

ᵉ 4.6% spread: under the 5% threshold, but the widest cell on this page. Treat it as indicative.
The `temp+top_p` cell had been **HELD, not published**, at **95.4 ±10.7** — an 11% spread, over the
5% threshold this page uses; publishing a number whose two runs disagree by 11% is how a spread gets
averaged away. It now reads **99.4 ±0.6 (0.6%)** and clears the threshold, so it is published. The
`temp-only` row moved 112.4 → **116.6** and is superseded for the reason below.

**Why the held cell was noisy, and what it exposed — three findings, none of them "we averaged more":**

1. **Not early EOS.** Every completion in the re-measure ran exactly 63 tokens, so the short-completion
   hypothesis this page raises elsewhere does not explain it. Ruled out by recording token counts
   rather than by assumption.
2. **Not a binary change.** The re-measured goinfer figure is ~3.7% above the original. Running the
   *original* binary (`686c9f8`) and the current one back-to-back **today** gives **116.5 vs 116.4** —
   identical. So the shift is session-to-session machine state, not code. Absolute sampled numbers on
   this box carry ~3.5% between-session drift; treat cross-session comparisons of them accordingly.
3. **The original phi3 row paired numbers from two different sessions.** Its goinfer and Ollama cells
   were measured by separate scripts, not interleaved — so its `1.12×` verdict combined a goinfer
   number carrying that drift with a peer number that did not (Ollama moved only 125.8 → 125.6 and
   121.8 → 121.4 across the same gap). The corrected, same-session verdict is **1.08×**. This is
   exactly what the page's own "interleaved cell by cell" rule exists to prevent, and it was skipped
   for these two rows.

   **The same defect applied to the gemma3-1b rows** (the same add-on script measured the peer side
   alone for both models), so those were re-measured too. There the impact was small — 1.12 → 1.13 and
   1.28 → 1.30 — which is the honest result: the construction flaw was real in both rows, and it
   happened to bite one and not the other. That is precisely why it cannot be judged from the output;
   a cross-session pairing is not visibly wrong, it is just not a measurement of the engines.

*What changed since the previous sampled numbers:* goinfer's `top_p` figure on qwen0.5b went
92.8 → 190.3 while the peer moved 266.6 → 266.2, i.e. the deficit went **2.87× → 1.40×** and the
change is entirely ours (P2b's parallel normalization, `686c9f8`).

### Greedy decode by KV depth

| depth | goinfer 0.5B | Ollama 0.5B | goinfer 1.5B | Ollama 1.5B |
|---|---|---|---|---|
| 128 | 318.9 | 269.4 | 217.6 | 195.4 |
| 512 | 243.2 | 269.6 | 181.9 | 176.6 ᵃ |
| 2048 | 244.0 | 266.4 | 157.5 | 179.5 |
| 3900 | 200.1 | 259.8 | 122.3 | 174.3 |

ᵃ High variance (spread 27.0), reproducing the same instability seen in the previous campaign on
v0.32.5 (146–182 over ten runs). Treat as indicative.

**Depth stops at 3900 because of `cudaCtxCap = 4096`** (the constant is declared near the top of
`backend/cuda/resident.go`; the line number is deliberately dropped here — this archive must stay readable
without re-indexing a live source file), the resident KV
capacity — not because 3900 was chosen as an interesting depth. 8k/16k/32k are unmeasurable on the
resident path until that cap is configuration-derived.

### Per-segment coefficients (µs per KV position) — and the step is a KERNEL SWITCH, not depth

| model | segment | goinfer | Ollama |
|---|---|---|---|
| qwen0.5b | 128→512 | +2.542 | −0.007 |
| qwen0.5b | 512→2048 | −0.009 | +0.029 |
| qwen0.5b | 2048→3900 | +0.485 | +0.051 |
| qwen1.5b | 128→512 | +2.349 | +1.419 |
| qwen1.5b | 512→2048 | +0.554 | −0.060 |
| qwen1.5b | 2048→3900 | +0.987 | +0.090 |

KV bytes/position (K+V, **f32** — the resident cache is f32): **0.5B 24.0 KB**, **1.5B 56.0 KB**.

goinfer's 128→512 coefficient is ~2.4–2.5 µs/pos on BOTH models despite different layer counts and
head dims, which a genuine per-position attention cost cannot do. A 6-cell A/B attributes it:

| depth | split-KV ON (default) | split-KV OFF | |
|---|---|---|---|
| 128 (below the 256-key gate) | 314.9 ±3.6 | 319.2 ±1.3 | equal — control |
| 512 | 239.7 ±4.4 | **290.0 ±5.6** | OFF **21% faster** |
| 2048 | 242.5 ±7.9 | **249.3 ±1.8** | OFF faster |

**Split-KV attention costs the 0.5B ~0.72 ms/token at 512 and ~0.11 ms at 2048.** It engages at
`splitkvMinKeys = 256` (the constant as it stood at `686c9f8`; replaced in §B6), inside the 128→512 segment, which is exactly why the
step is fixed-size and layer-count-insensitive. With it off the 0.5B coefficient is an ordinary
+0.820 / +0.366 µs/pos and the anomaly disappears.

The crossover in that constant was characterized on the **1.5B** ("break-even at 256, a clear win
from 384+"); it is **default-on for every model**, and on the 0.5B it is a net loss at both measured
depths. Note the published 0.5B depth curves — including the previous campaign's — were measured with
split-KV on and carry this cost. **→ Followed up and fixed in §B6 below; the constant was wrong on
its own geometry too.**

**Not launch latency.** CUDA graphs measured 1.01× on a fitting model (§10 / `docs/cuda-graphs-investigation.md`),
so this ~0.7 ms is small-kernel **execution** overhead. Do not re-propose graphs for it.

### On Ollama's depth behaviour — do not attribute it to flash attention

Earlier text on this page explains Ollama's flat depth curve as flash attention. **These rows were
measured with `OLLAMA_FLASH_ATTENTION:false` (the v0.32.6 default) and the 0.5B curve is still flat**
(0.029–0.051 µs/pos across 512→3900). So flash attention is not the explanation for the 0.5B, and the
honest statement is narrower: Ollama is **flat at depth, not across the whole range** — on the 1.5B it
shows the same 128→512 step goinfer does (+1.419 µs/pos), so part of that step is likely shared and
not goinfer-specific. Any mechanism claim beyond that is unmeasured. §D4's flash-attention
explanation should be read with this 2026-08-09 caveat rather than trusted as-is.

## v0.11.0 release qualification (2026-08-10) — go/no-go vs these anchors

> **⚠ RETIRED 2026-08-31 — withdrawn, not re-measured, and the decision is costed below.** It was
> measured before the 2026-08-25 re-anchor (driver `595.58.03`, Nobara 43, kernel
> `7.0.5-200.fc43`) and may not be quoted as current.
>
> **Why withdrawn rather than re-anchored.** This was a go/no-go for a tag that shipped on
> 2026-08-10, and its numbers were **never independent**: the table says so itself — "the §B6/§B7
> (CUDA) and §B3 (Metal) anchors below **are** the v0.11.0 numbers", carried by code-identity. Both
> of those anchors have since been re-anchored on the current stack (§B6.3, §B7.1). Re-running this
> leg would produce a fresh no-regression statement about a three-week-old tag, derived from
> anchors that are already current. There is no claim it would make quotable that §B6.3/§B7.1 do
> not already make.
>
> **⛔ AND THE FORWARD-LOOKING CLAUSE BELOW IS VOID — this is the load-bearing half of the
> retirement.** The table said it "doubles as v1.0's sweep **iff** the code delta between the two
> tags stays zero". **It has not stayed zero, by four orders of magnitude:** v0.11.0 → HEAD is
> **802 commits, 467 Go files changed, +48,477 / −2,066 lines**. Anyone reusing this table as v1.0's
> qualification would be qualifying a release against a codebase that no longer exists. v1.0 needs
> its own sweep; this table cannot stand in for one.

The v0.11.0 tag's delta from the last code commit (`6edd1ca`) is **docs-only** (README wording), so no
resident cell's numerics changed and the §B6/§B7 (CUDA) and §B3 (Metal) anchors below **are** the
v0.11.0 numbers — the sweep is a no-regression confirmation, not a re-measure.

| backend | qualification at the tag commit | verdict |
|---|---|---|
| **Metal** (M1 Pro) | re-run on device at the tag: snapshot golden **byte-identical**, LayerB **per-kernel parity vs CPU** (attention / gemvW8A8 / gemvW4A8 / rmsnorm / rope / swiglu), C11 argmax=full-logits, NaN-cosine gate — all green | **GO** — decode numerics unchanged |
| **CUDA** (RTX 2070 SUPER) | carries over from the §B6/§B7 anchors by **code-identity** (the tag path is byte-identical to their measurement commit); the box confirms via the CUDA tier of `go run ./cmd/gate gpu` before the tag is final | **GO (carry-over)** — box re-confirm is the box's step |

No regression vs anchors on either backend (code unchanged; Metal gates green). This table doubles as
v1.0's sweep **iff** the code delta between the two tags stays zero (v1.0 is planned as a data/docs-only
delta — see the v1.0 doc). **Judgment call flagged:** the CUDA half is carry-over-by-code-identity, not
a fresh box run; the strongest no-regression guarantee is that the code did not change, but a box
The GPU gate's CUDA pass is the owner's confirmation before the tag ships.


---

## §B6 — superseded by §B6.3

## B6 — Split-KV decode attention, re-gated (2026-08-09, P6a)

> **RE-ANCHORED 2026-08-27 on the Nobara 44 / driver `595.91.07` stack. The ratios did not move.**
> Re-measured with `scripts/bench_splitkv.py` — a harness that did not exist when the table below
> was made; the original 48 cells were driven ad hoc into a scratchpad that has since been cleared,
> so this section could be read but not reproduced. Raw cells and logs are now committed beside it:
> `b6-splitkv-force-6fa487f.json`, `b6-splitkv-bb42106.json` (+ `_run.log` each) in
> `docs/measurements/`. The re-anchored tables are in **§B6.3** below; the 2026-08-09 table that
> follows is kept as the record it was, on driver `595.58.03` / Nobara 43.

§B5 above flagged the split-KV gate as a follow-up. It turned out to be worse than "characterized on
one model": **the shipped constant `splitkvMinKeys = 256` was wrong on the geometry it was
characterized on, and the rule it encodes cannot be right for all geometries in any form.**

**Method.** 48 cells: 4 resident geometries × 6 KV depths × {split-KV ON, split-KV OFF}. Each cell is
a freshly started `serve` (so the arm is a process-level setting, never a mid-process toggle), int4
q4_K_M, greedy, `max_tokens=64`, one warm request discarded, then 2 blocks of 8 requests; the number
is the **client-timed inter-token rate from the first streamed token** (decode-only — prefill and TTFT
excluded), reported as the mean of the two block means with the block spread. Prompts are
**token-calibrated per depth** (repeated `" the"`, verified against `usage.prompt_tokens`) so a "512"
cell really attends ~512 keys. Anchor: goinfer `686c9f8`, driver 595.58.03, RTX 2070 SUPER (40 SMs).
OFF arm = `GOINFER_SPLITKV_ATTN=0`. Raw cells: `scratchpad/p6a.json`.

**Ratios are ON ÷ OFF; >1 means split-KV wins.** The 128 column is below the old gate on every model,
so it is the control — it should read ~1.000, and it does.

| geometry | nH | nKV | hd | L | 128 | 256 | 512 | 1024 | 2048 | 3900 |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-coder-0.5b | 14 | 2 | 64 | 24 | 1.023 | **0.839** | **0.819** | **0.869** | **0.955** | 1.197 |
| qwen2.5-coder-1.5b | 12 | 2 | 128 | 28 | 1.007 | **0.941** | **0.939** | 1.078 | 1.191 | 1.280 |
| gemma3-1b (win 512) | 4 | 1 | 256 | 26 | 0.989 | **0.890** | **0.909** | **0.919** | **0.941** | 1.084 |
| phi3-mini (MHA) | 32 | 32 | 96 | 32 | 1.001 | 0.993 | **0.969** | **0.919** | **0.815** | **0.754** |

Bold = the old default was a **live regression** there. The old gate fired from 256 up, so every bold
cell at 256+ was being paid in production. Worst single cells: **0.819** (0.5B at 512, −18%) and
**0.815 / 0.754** (phi3 at 2048 / 3900, −19% / −25%).

**Two separate defects.**

1. **The characterization overstated itself ~3–4× on its own geometry.** `TestSplitKVCrossover`
   measured the **1.5B** and reported "break-even at 256, a clear win from 384+". The 1.5B *loses* at
   256 and 512; its real crossover is in (512, 1024]. The cause is methodological, not arithmetic:
   that test times a tight in-process `ForwardArgmax` loop and takes **best-of-3 minimum**. Both
   choices flatter split-KV against real serving — the loop hides the per-token CPU dispatch a real
   request exposes, and best-of-min favours the higher-variance arm, which is consistently ON (spread
   3.6–6.4 tok/s vs OFF's 0.1–0.6). The test now carries this caveat in its docstring.
2. **A one-geometry constant was applied to every model.** qwen0.5b does not break even until ~2560
   (localized: 2560 → 1.019, 3072 → 1.061); phi3-mini **never** crosses over.

**Why the gate is a lookup and not a formula.** Split-KV buys occupancy and pays for it in DRAM:
`attn_batched` launches nH blocks and keeps the whole score row in **shared** memory; split-KV
materializes an nH×nWin f32 score array in **global** memory and touches it three times (scores
writes, softmax reads+writes, vsum reads) to fill the SMs that nH blocks leave idle. So

    net(nWin) ≈ (A − B)·nWin − 2·nLayers·T_launch

with A growing with the occupancy deficit (it needs nH ≪ SM count) and B growing with nH. A > B gives
a crossover; **A < B means split-KV never wins and the deficit widens with depth** — which is exactly
phi3-mini's monotone 0.993 → 0.754 (nH=32 on a 40-SM part: almost no deficit to recover, and the
largest score array of the four). This is why no formula fits: a formula gate has the shape
**"ON iff nWin ≥ f(geometry)"**, which always predicts ON wins at sufficient depth. **phi3 falsifies
that shape, not merely its constants.** Two candidate laws (`nLayers/(nH·hd)` and `nLayers/(nKV·hd)`)
additionally underpredicted the 0.5B crossover by ~2×. Shipped as a measured per-geometry table with a
"never" class and a conservative default, cited beside the constants in `backend/cuda/resident.go` and pinned
by `TestSplitKVGate_measuredGeometries`.

**Asymmetric loss.** Firing early costs up to 18–25%; firing late costs a few percent, because OFF's
slope near the crossover is mild. Every threshold is therefore rounded **up**, and an unmeasured
geometry gets the conservative default rather than an extrapolation.

**A structural bug fixed at the same time: the gate tested the wrong quantity.** It compared the raw
position `nKeys`, but the kernel's work is set by the **effective attended span** `nWin` (window-clamped).
A sliding-window layer never attends more than `window` keys, so gemma3-1b's window-512 layers were
taking the split path at a 512-key span — its loss regime — at *every* depth past the window, which is
why its curve above is a mixture and stays below 1.0 out to 2048. The gate is now evaluated **per
layer on `nWin`**. Both arms are byte-identical, so a layer changing arms mid-request as `nWin` grows
is safe by construction.

### B6.1 — What the new default recovers (measured on the fixed binary)

Same harness and anchor; `DEF` is the shipped default, `OFF`/`ON` are the forced arms. `old DEF` is
the previous default (= the forced-ON number, since the old gate fired at every depth here).

| model | depth | old DEF | new DEF | forced OFF | forced ON | recovery |
|---|---|---|---|---|---|---|
| qwen2.5-coder-0.5b | 512 | 240.0 | **286.6** | 282.0 | 240.0 | **1.19×** |
| qwen2.5-coder-0.5b | 2048 | 240.0 | **250.2** | 250.8 | 240.0 | **1.04×** |
| qwen2.5-coder-1.5b | 512 | 182.2 | **195.0** | 194.1 | 182.2 | **1.07×** |
| qwen2.5-coder-1.5b | 1024 | 182.3 | **182.6** | 169.1 | 182.3 | 1.00× (see below) |
| gemma3-1b | 512 | 152.7 | **167.7** | 168.0 | 152.7 | **1.10×** |
| gemma3-1b | 1024 | 147.4 | **161.5** | 163.5 | 147.4 | **1.10×** |
| gemma3-1b | 2048 | 147.3 | **155.6** | 155.9 | 147.3 | **1.06×** |
| gemma3-1b | 3900 | 154.5 | **163.0** | 142.4 | 154.5 | **1.055×** |

Three things to read off this table:

- **The gate still engages where split-KV genuinely wins.** The qwen1.5b 1024 row is unchanged by
  design: `new DEF 182.6 ≈ forced ON 182.3`, and both beat `forced OFF 169.1` by 1.08×. This is not a
  blanket disable — 1024 is exactly that geometry's measured threshold, and the gate fires there.
- **Below threshold, `new DEF ≈ forced OFF`**, which is the expected no-op result.
- **The gemma3 3900 row beats *both* uniform arms** (163.0 vs 154.5 all-split and 142.4 all-single).
  That is the per-layer `nWin` gate doing the thing only it can do — the global-attention layers
  (nWin = 3900) take the split path while the window-512 layers stay on `attn_batched`. **No per-model
  gate can reach this point, whatever constant it uses**, because the right answer differs *between
  layers of the same model at the same position*.

### B6.2 — Anchored depth rows, re-measured on the fixed binary

The §B5 "Greedy decode by KV depth" rows above **stay as published** — they are the honest record of
what `686c9f8` did. These are the same cells on the P6a binary, default settings, same harness and
anchor. Ollama columns are unchanged (v0.32.6, `OLLAMA_FLASH_ATTENTION:false`) and are repeated only
so the comparison is readable.

| depth | goinfer 0.5B `686c9f8` | goinfer 0.5B **P6a** | Ollama 0.5B | goinfer 1.5B `686c9f8` | goinfer 1.5B **P6a** | Ollama 1.5B |
|---|---|---|---|---|---|---|
| 128 | 318.9 | 320.9 | 269.4 | 217.6 | 218.5 | 195.4 |
| 512 | 243.2 | **286.6** | 269.6 | 181.9 | **195.0** | 176.6 ᵃ |
| 2048 | 244.0 | **250.2** | 266.4 | 157.5 | 157.0 | 179.5 |
| 3900 | 200.1 | 200.8 | 259.8 | 122.3 | 122.1 | 174.3 |

ᵃ Same high-variance caveat as §B5.

**Depths where the gate decision did not change re-measure unchanged** — 128 (below threshold either
way), 2048 on the 1.5B and 3900 on both (the gate fires in both the old and new schemes). That is the
no-collateral-perturbation check: this was a selection change, and only the cells whose selection
flipped moved.

**One peer comparison changes sign, in goinfer's favour.** At 512 on the 0.5B, `686c9f8` read 243.2
vs Ollama's 269.6 — Ollama ahead by 1.11×. The corrected number is 286.6, i.e. **goinfer ahead by
1.06×**. The 1.5B at 512 goes from 1.03× to **1.10×** ahead. Both were self-inflicted by the gate, not
engine differences.

**The §B5 sampled/G11 rows are unaffected and were not re-run.** Those cells use a 129-token prompt,
so their deepest `nKeys` is 193 — below even the old 256 gate. They never paid this cost, so no
sampled figure and no README row moves because of P6a.

**NOT DEVICE-PORTABLE.** The occupancy term scales with SM count and every cell here is one 40-SM
Turing part. On a much wider GPU, nH=32 would be starved and phi3's "never" would not hold. Re-measure
per device class; do not rescale these on paper. `GOINFER_SPLITKV_MIN_KEYS=<n>` now overrides the
threshold on a stock binary (0 ⇒ always split) so re-characterization no longer needs a rebuild —
needing one is part of why a refuted number survived.


---

## §B7 — superseded by §B7.1

## B7 — Deep context: 8k/16k/32k decode (2026-08-09, cap-raise leg)

> **RE-ANCHORED 2026-08-27 — see §B7.1 below, and read the direction before quoting the ratio.**
> goinfer's deep-context decode did **not** move: at the depth-matched 32000 cell it reads **39.1**
> against the **39.0** recorded here. The peer did — Ollama is **40% slower** at that same depth
> (128.4 vs 215.9). So the headline ratio improving from **Ollama 5.54× to 3.28×** is the peer
> moving, not goinfer closing a gap, and quoting it as a goinfer win would be wrong. Note the peer
> is a DIFFERENT VERSION on the two anchors (v0.32.6 then, v0.32.5 now). The rows below stay as the
> `595.58.03` / v0.32.6 record they are.

§B5 recorded that every depth curve this project had published stopped just under 4096 because
`cudaCtxCap` was a compile-time constant — infrastructure, not a chosen depth. The cap is now
configuration-derived (`-ctx`, `ca29d6c`), so these are the first cells past it.

> **SCOPE — cells deliberately NOT measured, and why.** The **1.5B at 32000 was skipped**, as was any
> cell past 32000. This was a decision, not an omission or a silent truncation. The 1.5B/32000 goinfer
> cell alone costs 45–70 minutes (six 32k prefills on the larger model) and no decision turns on it:
> the per-position coefficient had already plateaued, and the 0.5B 32000 pair — kept precisely as the
> bend-detection probe — confirmed no second regime change past 16k. A louder version of the same
> answer was not worth the hour. **`-ctx 32768` is separately and functionally verified** by the
> cap-raise gates (resident build at 32768, VRAM +1570 MiB against a predicted +1568, clean fail-fast,
> `checkCap` at the new cap) — the skipped cells are throughput numbers, not a capability question. A
> future campaign can fill them against this same anchor.

**Method.** Same anchor and discipline as §B5/§B6: fresh server per cell, interleaved engine by
engine, same GGUF both sides, token-calibrated prompts verified against `usage.prompt_tokens`,
client-timed inter-token rate from the first streamed token (**decode-only** — prefill and TTFT
excluded). goinfer `ca29d6c` at `-ctx 32768`; Ollama **v0.32.6** with `num_ctx 32768`,
`OLLAMA_FLASH_ATTENTION:false`, and the `ollama ps` CONTEXT column captured per cell (it read `32768`
on every one). **One protocol difference, deliberate:** a 32k prefill costs orders of magnitude more
than the decode being measured, so deep cells use fewer requests with more decode tokens each
(`num_predict` 128, 1 warm + 2×2) instead of the shallow harness's 17 completions. Run-to-run spreads
came out at 0.0–0.7 tok/s, so the smaller sample did not cost precision. Deepest cell is **32000, not
32768**: prompt + chat template + the 128 generated tokens must fit inside the 32768 cap.

**Decode tok/s by KV depth** (the shallow rows are §B6.2's, same anchor, repeated for continuity):

| depth | goinfer 0.5B | Ollama 0.5B | | goinfer 1.5B | Ollama 1.5B | |
|---|---|---|---|---|---|---|
| 128 | 320.9 | 269.4 | goinfer 1.19× | 218.5 | 195.4 | goinfer 1.12× |
| 512 | 286.6 | 269.6 | goinfer 1.06× | 195.0 | 176.6 | goinfer 1.10× |
| 2048 | 250.2 | 266.4 | Ollama 1.06× | 157.0 | 179.5 | Ollama 1.14× |
| 3900 | 200.8 | 259.8 | Ollama 1.29× | 122.1 | 174.3 | Ollama 1.43× |
| 8192 | 124.4 | 259.1 | **Ollama 2.08×** | 80.7 | 164.0 | **Ollama 2.03×** |
| 16384 | 70.6 | 239.7 | **Ollama 3.39×** | 48.3 | 154.4 | **Ollama 3.20×** |
| 32000 | 39.0 | 215.9 | **Ollama 5.54×** | *skipped* | *skipped* | — |

**These deep cells measure the CORRECTED kernel selection** (`2693dce`): the split-KV decode attention
is now gated per geometry and per layer, so the 0.5B takes the split path only at ≥3072 effective keys
and the 1.5B at ≥1024. Every cell here at 8192+ therefore *is* on the split-KV path for both models.
**Do not diff these against any pre-`2693dce` depth curve** without accounting for that — the old
default engaged split-KV from 256 keys up and was a net loss on most geometries below ~2560.

### Per-segment coefficients — µs per KV position

| segment | goinfer 0.5B | Ollama 0.5B | goinfer 1.5B | Ollama 1.5B |
|---|---|---|---|---|
| 128→512 | +0.971 | −0.007 | +1.436 | +1.419 |
| 512→2048 | +0.330 | +0.029 | +0.808 | −0.060 |
| 2048→3900 | +0.531 | +0.051 | +0.983 | +0.090 |
| 3900→8192 | +0.713 | +0.002 | +0.979 | +0.084 |
| 8192→16384 | +0.748 | +0.038 | +1.015 | +0.046 |
| 16384→32000 | +0.735 | +0.029 | *skipped* | *skipped* |

**There IS a regime change, and it completes — it does not compound.** goinfer's per-position cost
rises from **+0.330 µs/pos** mid-range to a **plateau of ~+0.74** (0.5B) and **~+1.0** (1.5B), reached
by roughly 8k. The 16384→32000 probe is what establishes the plateau rather than assuming it:
**+0.748 → +0.735 is flat.** So deep decode is **linear in depth with a large fixed coefficient**, not
superlinear. That distinction matters — a superlinear curve would mean deep context is unreachable in
principle; a linear one with a bad constant means it is an optimization target with a predictable cost.

Against the peer that constant is a flat **~25× penalty** (0.735 vs 0.029 on the 0.5B; 1.015 vs 0.046
on the 1.5B). The 5.54× throughput gap at 32k is that constant integrated over depth, not an
accelerating divergence.

### B7 control — the cap change did not move the shallow numbers

> *Renumbered in the 2026-08-31 move: this subsection was headed `B7.1`, colliding with the
> unrelated **§B7.1 re-anchor** that remains on the live page. Only the heading changed.*

Two controls, because the obvious one is not sufficient. The deep table's coefficients are computed
against the shallow rows, so it is not enough that the **default** cap still reproduces them — the
deep cells were measured at `-ctx 32768`, and if merely *allocating* a 32k KV slowed shallow decode
(larger buffers, worse locality) the anchor would be wrong and every coefficient with it. So the
shallow depths were re-measured on the cap binary (`ca29d6c`) in **both** arms:

| model | depth | anchor (`2693dce`) | `ca29d6c` default | `ca29d6c` `-ctx 32768` |
|---|---|---|---|---|
| 0.5B | 128 | 320.9 | 312.7 ᶜ | 309.3 |
| 0.5B | 512 | 286.6 | 286.6 ᶜ | 284.2 |
| 0.5B | 2048 | 250.2 | 249.9 | 248.7 |
| 0.5B | 3900 | 200.8 | 199.5 | 199.0 |
| 1.5B | 128 | 218.5 | 216.0 | 216.7 |
| 1.5B | 512 | 195.0 | 192.1 | 193.6 |
| 1.5B | 2048 | 157.0 | 156.8 | 156.9 |
| 1.5B | 3900 | 122.1 | 121.8 | 122.0 |

Every cell reproduces within **2.6%**, most within 1%, in both arms. So the cap change is
allocation-only as claimed, **and** running with a 32k cap costs nothing at shallow depth — the deep
table's anchor is sound.

ᶜ **These two cells were re-run, and the reason is worth recording.** In the first pass they read
**151.0** and **258.7** — a −52.9% and −9.7% "regression" that appeared *only* in the default arm
while the same cells in the `-ctx 32768` arm were clean. A real regression cannot be arm-specific in
that direction. They were cells 1 and 2 of the run, launched immediately after the deep sweep's Ollama
server was killed, and Ollama holds a model resident for minutes after its last request: the first
cells were contending for the GPU with a process that was still unloading. Re-run on a verified-idle
device they read 312.7 and 286.6. The lesson is the harness's, not the engine's — **a fresh-server
protocol does not protect against the _previous_ engine still holding the device**, and interleaved
peer benchmarking makes that a standing hazard rather than a one-off.

### The deep gap is NOT DRAM bandwidth — and the alternative is falsified, not assumed

Each decode token attends the whole KV cache, so the bytes it must read are known exactly from the
cache geometry (§B5: **24.0 KB/position** on the 0.5B, **56.0 KB/position** on the 1.5B, f32, K+V):

| model | depth | engine | KV MB read/token | GB/s | % of 448 GB/s peak |
|---|---|---|---|---|---|
| 0.5B | 16384 | goinfer | 393.2 | 27.8 | **6.2%** |
| 0.5B | 16384 | Ollama | 393.2 | 94.3 | 21.0% |
| 1.5B | 16384 | goinfer | 917.5 | 44.3 | **9.9%** |
| 1.5B | 16384 | Ollama | 917.5 | 141.7 | 31.6% |

**goinfer moves KV at 6–10% of peak bandwidth at depth**, and **Ollama is ~3.2× faster reading
identical bytes.** Whatever bounds deep decode here, it is not DRAM traffic — which is why a
byte-count reduction (KV quantization) cannot be the CUDA speed lever; see P4 in

*The competing read model is ruled out, not waved away.* If each GQA query head re-read its own KV
head's bytes (×7 on the 0.5B, ×6 on the 1.5B), Ollama would sit at **147–190% of peak — physically
impossible**. So the bytes are read ~once. Even under that falsified upper bound goinfer never exceeds
59% of peak, so the conclusion survives either model. This is arithmetic from measured throughput plus
known geometry, **not an ncu profile** — a profile could refine the number, not flip the sign.


---

## §B9 — STALE relocated README tables

## B9 — tables relocated from the README front page (2026-08-27)

> **⚠ STALE — measured against Ollama v0.32.6 on the pre-2026-08-25 stack.** Not a current claim.
> §B8 above supersedes the greedy decode rows with the same models on the re-anchored stack, and
> its tables carry the peer columns these ones do. Kept because two things here exist nowhere else:
> the **sampling-configuration table** (goinfer's non-greedy paths against the peer's), which §B8
> does not cover, and the v0.32.6-era decode figures the sampling rows were taken beside.
>
> Relocated verbatim while shortening the README; nothing was re-measured, re-derived or edited.

### Compared with Ollama v0.32.6

> **⚠ The current peer anchor is [docs/benchmarks.md](benchmarks.md) §B8** — re-measured
> 2026-08-26 on driver 595.91.07 against **Ollama v0.32.5**, greedy, three models, four depths,
> 33/33 cells. The rows in this section are against **v0.32.6** on the old stack and are kept
> because they carry the sampled configurations and the per-cell annotations §B8 does not have.
> **Do not mix the two**: different peer version, different OS. §B8 records that Ollama itself
> reproduced its 2026-08-09 greedy numbers to within 0.7% across the upgrade, which is why the
> goinfer-side deltas there are attributable.

Secondary, and annotated — read the absolute numbers above and the cgo-free property first. Same
measurements as the tables above, with the peer measured **identically**: both engines driven over
their own HTTP server, client-timed inter-token rate, **interleaved cell-by-cell with a server
restart between cells**, the **same weights** on both sides — verified **per tensor** by
`scripts/gguf_same_weights.py`, *not* by file md5 (see below) — sampling sent
explicitly to each. Peer: **Ollama v0.32.6** (`OLLAMA_FLASH_ATTENTION:false`, its default), except
the one row footnoted ᵇ, which is carried from the earlier v0.32.5 campaign and labelled as such.

**Greedy, by KV depth** (re-measured 2026-08-09, goinfer `2693dce` vs Ollama **v0.32.6**,
`OLLAMA_FLASH_ATTENTION:false`, `num_ctx` verified per cell, interleaved with a server restart per
cell):

| context | goinfer 0.5B | Ollama | | goinfer 1.5B | Ollama | |
|---|---|---|---|---|---|---|
| 128 | 320.9 ±0.0 | 269.4 ±0.4 | goinfer 1.19× | 218.5 ±0.9 | 195.4 ±0.0 | goinfer 1.12× |
| 512 | 286.6 ±2.4 | 269.6 ±0.3 | **goinfer 1.06×** | 195.0 ±0.8 | 176.6 ±27.0 ᵃ | goinfer 1.10× |
| 2048 | 250.2 ±1.0 | 266.4 ±1.4 | Ollama 1.06× | 157.0 ±0.6 | 179.5 ±0.3 | Ollama 1.14× |
| 3900 | 200.8 ±0.0 | 259.8 ±0.2 | Ollama 1.29× | 122.1 ±0.2 | 174.3 ±0.1 | Ollama 1.43× |

ᵃ The peer's rate in this one cell varied widely (spread 27.0, and 146–182 across ten runs in the
previous campaign) — wider than the gap between the engines. Treat that cell as indicative only.

**What changed from the previously published rows, in both directions.** The 0.5B 512 cell **changes
sign** — it read `Ollama 1.06×` and is now `goinfer 1.06×`; the 0.5B 2048 gap narrows from
`Ollama 1.11×` to `Ollama 1.06×`; the 1.5B 512 lead is essentially unchanged (1.11× → 1.10×). Going
the other way, the **1.5B 3900 deficit widens slightly, 1.42× → 1.43×**, and 128/2048 on the 1.5B and
128/3900 on the 0.5B are unchanged. The improvements are goinfer's own regression being removed
(`2693dce`), not the peer moving; the peer columns are a fresh v0.32.6 measurement, which is why they
differ slightly from the v0.32.5 numbers these rows previously carried.

Still ahead at short context, behind at long, the gap widening with depth: Ollama's flash attention
holds nearly flat (269 → 260 on 0.5B) while goinfer decays (321 → 201).

> **Why not md5, and why these rows are pending a refresh (2026-08-25, v0.15.0).**
>
> **The md5 guarantee these tables used to claim was unsatisfiable and never held.** `ollama create`
> repacks a GGUF in a different **tensor order**: metadata keys and values identical, tensor names,
> shapes and types identical, every **offset** different. So the file hash — and any tail slice of
> it — differs even when the weights are bit-identical, for every model, always. It is replaced by
> a per-tensor comparison at each file's own offsets (`scripts/gguf_same_weights.py`), which is what
> fairness actually rests on and which **does** pass: **339/339**, **339/339** and **291/291**
> tensors identical for the three models now used.
>
> **The numbers above predate this release's CPU and attention work and are NOT re-measured for
> v0.15.0.** A 2026-08-22 run at `5b040f2` against the same Ollama v0.32.6 reproduced the 1.5B row
> and the depth-3900 rows closely, but read **0.5B @128 = 284.3 tok/s (goinfer 1.08×)** against the
> **320.9 (1.19×)** published here. One cell moving while its neighbours hold is more often a
> measurement artifact than a regression, and it was **not** confirmed by a second run — so neither
> figure is being promoted over the other here. Then the A1 attention restructure (2.4–2.8×), the
> W4A8 row4 repack and the int4-mode LM head all landed, which moves the goinfer column again.
> **Treat this section as v0.14.0-era until a fresh interleaved run is done at the v0.15.0 tag.**
> Method and raw data: `docs/measurements/bench-peer-v0.15.0-2026-08-22.md`,
> `docs/measurements/mac-cpu-decode-vs-ollama-2026-08-22.md`.

**By sampling configuration, 128 context** (re-measured 2026-08-09, goinfer `686c9f8` vs Ollama
**v0.32.6**, `OLLAMA_FLASH_ATTENTION:false`, `num_ctx` verified per cell):

| configuration | goinfer 0.5B | Ollama | goinfer gemma3-1b | Ollama |
|---|---|---|---|---|
| greedy (`temperature 0`) | 318.9 | 269.4 | — | — |
| `temperature 0.8` + `top_k 40` | 268.8 ᵇ | 284.7 ᵇ | — | — |
| `temperature 1.0`, no truncation (goinfer's default) | 219.2 | 269.0 | 131.7 ᵈ | 149.1 ᵈ |
| `temperature 0.8` + `top_p 0.95` | 190.3 | 266.2 | 115.2 ᵈ | 149.6 ᵈ |

The `temperature 1.0`, no truncation row: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.

ᵇ `top_k` row carried from the previous campaign (Ollama v0.32.5) — not re-measured in this pass.

ᵈ gemma3-1b cells **re-measured 2026-08-09** with both engines interleaved in one session (the
original pair was measured by separate scripts, which is not a valid engine comparison — see
`docs/benchmarks.md` §B5). The verdicts barely moved (1.12× → 1.13×, 1.28× → 1.30×).

**Where this leaves sampled decoding.** goinfer is **1.08–1.40× behind** the peer under sampled
configurations, down from 2.1–2.9× before the parallel-normalization work (`686c9f8`): the qwen0.5b
`top_p` figure went 92.8 → 190.3 tok/s while the peer was unchanged (266.6 → 266.2). Greedy and
`top_k` remain the fastest paths — see the sampling note above. phi3-mini's previously held `top_p`
cell has been **re-measured and published** (99.4 ±0.6, a 0.6% spread against the 5% threshold —
Ollama 1.22×), together with its `temp-only` row, as a fresh same-session interleaved pair;
`docs/benchmarks.md` §B5 records the re-measure and what the original row got wrong.
The temperature-only figures in this range: Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like.

Absolute tok/s are **not** comparable across the CUDA and Metal sections — that would compare two
graphics cards, not two engines. Method, hardware and history:
[docs/benchmarks.md](benchmarks.md).

---

## Sources — retired entries (moved 2026-09-05)

Provenance lines from the live page's *Sources* list whose rows are now on this page:

`docs/completed/gpu-assessment.md` §0.0 (GPU residency: 89.7 / 51.7 tok/s; 61% / 71% of CUDA at
equal quant; commit `eaf9a6c`, 2026-06-08) · `CHANGELOG.md` v0.4.0/v0.5.0 (prefill 3.4× / 1.7×;
MoE prefill `08acc11`) · `CHANGELOG.md` v0.5.0 (the 7B int4 row: **51.7 vs llama.cpp-CUDA 72.8
tok/s = ~71%** — this peer figure lives in CHANGELOG, not gpu-assessment) · **§B2 (cgo-free
CUDA)** — measured 2026-07-16 on this repo at commit `7557723`, RTX 2070 SUPER / driver 595.58.03,
peer Ollama 0.5.7 via `/api/generate`; goinfer via `cmd/serve` `/v1/chat/completions`; both
wall-clock, best of 3 warm; lab notes in `docs/completed/task-cuda-cgofree-spike.md`.

---

## §B8's WebGPU column and its "38 / 41 / 63%" footnote — RETIRED 2026-11-23

Moved here verbatim from `benchmarks.md` §B8's backend table (measured 2026-08-26, goinfer `a161bd6`, the Nobara 44 / driver
595.91.07 stack). It is superseded by WG0's reading, `benchmarks.md` §B8.1 and
`measurements/webgpu-baseline-2026-11/README.md`: WebGPU at 45 / 51 / 75% of goinfer's CUDA at depth 128 (a different build and session, so the
two figures are indicative against each other only), and at 13 / 17 / 39% at depth 2048, which this block's depth-128 figure did not show. That
reading was itself superseded on 2026-12-23 and is the next block. The table
below is the whole block as it stood, CPU and Ollama columns included.

| model | goinfer CPU (tok/s) | Ollama CPU (tok/s) | goinfer CUDA (tok/s) | Ollama CUDA (tok/s) | goinfer WebGPU ⁱ (tok/s) |
|---|---|---|---|---|---|
| 0.5B | **46.9** (2026-09-23) | 57.1 ±0.0 | **332.7** ±4.9 | 268.7 ±0.9 | 127.6 ±1.0 |
| 1.5B | **19.4** (2026-09-23) | 23.8 ±0.0 | **220.8** ±1.0 | 195.8 ±0.1 | 90.1 ±0.4 |
| 7B | **5.0** (2026-09-23) | 6.0 ±0.0 | 73.1 ±0.0 | 72.8 ±0.1 | 46.1 ±0.0 |

ⁱ **Cross-backend, not a peer cell.** Ollama has no WebGPU build, so this column has no counterpart
and must never be presented as a like-for-like comparison. It is here to place goinfer's portable
backend against its own native one: WebGPU runs at **38 / 41 / 63%** of goinfer's own CUDA at 0.5B /
1.5B / 7B — the gap narrows as the model grows, which is what a dispatch-overhead story predicts.

---

## §B8.1's November reading of WebGPU against goinfer's own CUDA and Metal — superseded 2026-12-23

Moved here verbatim from `benchmarks.md` §B8.1 (measured 2026-11-20 and 2026-11-23, goinfer `018cbe74c`). The same cells were
measured again on 2026-12-23 with newer servers: `benchmarks.md` §B8.1 and `measurements/webgpu-shares-2026-12/README.md`. Links in
the block are as they stood.

### B8.1's first-token rows, 2026-12-23 morning

Superseded the same day by a session on newer servers, after three changes to WebGPU's int4 prefill. goinfer `0ee39f022`, both arms; machines, models and
method as in `benchmarks.md` §B8.1. Raw: `measurements/webgpu-shares-2026-12/README.md`.

| RTX 2070 SUPER, 8 GB | CUDA | WebGPU | WebGPU's share of CUDA's speed |
|---|---|---|---|
| TTFT 0.5B, 1,052-token prompt | 43.1 ms | 220.1 ms | **0.197** (0.194–0.198) |
| TTFT 1.5B, 1,052-token prompt | 102.9 ms | 535.0 ms | **0.192** (0.192–0.194) |
| TTFT 7B, 1,052-token prompt | 460.9 ms | 1,917.8 ms | **0.240** (0.240–0.241) |

| M1 Pro, 16 GB | Metal | WebGPU | WebGPU's share of Metal's speed |
|---|---|---|---|
| TTFT 0.5B, 1,052-token prompt | 255.5 ms | 1,299.6 ms | **0.197** (0.191–0.204) |
| TTFT 1.5B, 1,052-token prompt | 875.5 ms | 3,911.9 ms | **0.224** (0.223–0.226) |

### B8.1 — goinfer's WebGPU against its own native backends (WG0, 2026-11-20/23)

**Cross-backend, never a peer cell:** Ollama has no WebGPU build, so nothing here compares goinfer with another engine. Each
fraction is goinfer's WebGPU backend divided by goinfer's own native backend on the same box, same build, same session,
per A B B A pair; median of 4 pairs, min–max beside it. TTFT fractions are the native TTFT ÷ the WebGPU TTFT, so every
column reads as WebGPU's share of the native speed. Full tables, per-pair values, the prediction it was graded against and
the raw files: [`measurements/webgpu-baseline-2026-11/README.md`](measurements/webgpu-baseline-2026-11/README.md).

**nobara-pc, 2026-11-20 12:09–12:43 PST** (WebGPU over Vulkan against CUDA). goinfer `018cbe74c`, aikit v1.76.0 · RTX 2070 SUPER,
driver 595.112.07, Ryzen 7 3700X, Linux 7.3.0-202.nobara.fc44 · qwen2.5-coder 0.5B / 1.5B and qwen2.5-7b-instruct, Q4_K_M GGUF from
`~/models` on NVMe, `-quant int4` on both arms, ctx 4096, greedy, seed 1 · one exclusive timing-lock session, load settled under
0.8 before each step, page cache evicted before each cell, the desktop compositor holding 19 MiB of the card · both arms on their resident decode path.

| cell | CUDA | WebGPU | WebGPU's share of CUDA's speed (decode: WebGPU ÷ CUDA tok/s; TTFT: CUDA ÷ WebGPU ms) |
|---|---|---|---|
| decode 0.5B @128 | 521.2 tok/s | 236.6 tok/s | **0.454** (0.452–0.456) |
| decode 1.5B @128 | 277.1 tok/s | 141.9 tok/s | **0.512** (0.511–0.513) |
| decode 7B @128 | 86.1 tok/s | 64.2 tok/s | **0.745** (0.745–0.746) |
| decode 0.5B @2048 | 447.2 tok/s | 58.0 tok/s | **0.130** (0.129–0.130) |
| decode 1.5B @2048 | 250.1 tok/s | 42.3 tok/s | **0.169** (0.169–0.169) |
| decode 7B @2048 | 79.2 tok/s | 30.9 tok/s | **0.389** (0.388–0.390) |
| TTFT 0.5B, 1,052-token prompt | 62.3 ms | 628.1 ms | **0.099** (0.098–0.101) |
| TTFT 1.5B, 1,052-token prompt | 168.9 ms | 1,433.5 ms | **0.118** (0.116–0.120) |
| TTFT 7B, 1,052-token prompt | 760.5 ms | 4,234.4 ms | **0.180** (0.179–0.180) |

**MacBook Pro M1 Pro (14-core GPU), 2026-11-23 08:18–09:01 PST** (WebGPU over Metal against goinfer's Metal backend). goinfer `018cbe74c`,
aikit v1.76.0, macOS 26.7.3 · qwen2.5-coder 0.5B / 1.5B Q4_K_M GGUF from `~/models` on the internal SSD, `-quant int4` on both arms,
ctx 4096, greedy, seed 1 · one exclusive timing-lock session with Francis's apps open (the idle gate waited up to 208 s before a cell;
decode cells started at load 1.3–1.9); on battery for part of it and on AC for the rest, read for a power effect and none found (the record's
§ "Power source"). The 7B was not run on the Mac.

| cell | Metal | WebGPU | WebGPU's share of Metal's speed (decode: WebGPU ÷ Metal tok/s; TTFT: Metal ÷ WebGPU ms) |
|---|---|---|---|
| decode 0.5B @128 | 209.8 tok/s | 61.2 tok/s | **0.292** (0.289–0.293) |
| decode 1.5B @128 | 99.2 tok/s | 36.8 tok/s | **0.371** (0.370–0.377) |
| decode 0.5B @2048 | 174.8 tok/s | 27.8 tok/s | **0.159** (0.157–0.159) |
| decode 1.5B @2048 | 91.1 tok/s | 18.2 tok/s | **0.201** (0.195–0.206) |
| TTFT 0.5B, 1,052-token prompt | 289.1 ms | 2,739.9 ms | **0.106** (0.105–0.106) |
| TTFT 1.5B, 1,052-token prompt | 1,041.7 ms | 7,811.0 ms | **0.133** (0.128–0.159) |

What the numbers say, and what they do not:
- At depth 128 the gap narrows as the model grows on nobara (0.45 / 0.51 / 0.75), which fits a dispatch-overhead story; this
  run did not test that story. At depth 2048 the gap is far wider at every size on both boxes: WebGPU keeps 13 / 17 / 39% of CUDA's
  rate on nobara and 16 / 20% of Metal's on the Mac. WebGPU loses 52–75% of its depth-128 rate by 2048 on nobara (55% / 51% on the Mac); CUDA loses 8–14% (Metal 17% / 8%).
  Where that token goes is not established (the profile is WG1's open question).
- The nobara depth-128 fractions are higher than the retired 38 / 41 / 63%. Both arms moved between builds and sessions, so that is not
  a measured speedup of WebGPU (`measurements/noise-registry.md`, TE3).
- The longest conversation that fits, from each server's banner: WebGPU's KV is f32 only and its cap is 16,384 positions; CUDA's default f16 KV and Metal
  reach the model's 32,768-position window. On the 8 GB card the 7B plans 1 conversation on WebGPU where CUDA plans 4.
- Not measured: WebGPU speed on any other GPU. The Intel Iris Plus 645 (Mesa Vulkan) ran correctness only, with no timing published
  (`measurements/webgpu-intel-2026-11/README.md`); AMD and DX12 have not been run. No WebGPU-versus-peer comparison exists.

---

## §B18's CUDA rows of 2026-12-23 — superseded 2027-01-01

Moved verbatim when the rows were read again against llama.cpp v1.3.0 and Ollama 0.40.26 (`benchmarks.md` §B19). The machine, build and sampling lines are still in `benchmarks.md` §B18.

**RTX 2070 SUPER, at the defaults (`q4k`; the 26B at `int4`):**

| model | cell | goinfer | Ollama 0.40.25 | ratio | llama.cpp v1.2.0 | ratio |
|---|---|---:|---:|---|---:|---|
| 0.5B | first token, 512 tokens, ms | 50.2 | 34.2 | 0.68 (0.648–0.729) no graded claim | 37.2 | 0.74 (0.687–0.820) no graded claim |
| 1.5B | first token, 512 tokens, ms | 80.3 | 68.4 | 0.85 (0.847–0.897) no graded claim | 72.8 | 0.91 (0.893–0.963) no graded claim |
| 7B | first token, 512 tokens, ms | 322 | 250 | 0.78 (0.766–0.798) **BEHIND** | 268 | 0.83 (0.821–0.842) **BEHIND** |
| gemma3-1b | first token, 512 tokens, ms | 93.3 | 61.5 | 0.66 (0.647–0.686) **BEHIND** | 63.0 | 0.68 (0.667–0.704) **BEHIND** |
| phi3-mini | first token, 512 tokens, ms | 214 | 195 | 0.92 (0.826–0.922) no graded claim | 197 | 0.92 (0.831–0.940) no graded claim |
| Gemma 4 26B-A4B | first token, 512 tokens, ms | 1,749 | 1,226 | 0.70 (0.687–0.715) **BEHIND** | | not measured |
| phi3-mini | first token, 1,024 tokens, ms | 427 | 386 | 0.90 (0.844–1.051) no graded claim | 380 | 0.89 (0.831–1.009) no graded claim |
| 0.5B | first token, 3,900 tokens, ms | 422 | 240 | 0.57 (0.558–0.570) **BEHIND** | 237 | 0.56 (0.547–0.566) **BEHIND** |
| 1.5B | first token, 3,900 tokens, ms | 590 | 562 | 0.95 (0.931–0.956) **BEHIND** | 546 | 0.93 (0.901–0.931) **BEHIND** |
| 7B | first token, 3,900 tokens, ms | 2,352 | 2,024 | 0.86 (0.826–0.867) **BEHIND** | 1,983 | 0.84 (0.809–0.846) **BEHIND** |
| gemma3-1b | first token, 3,900 tokens, ms | 658 | 369 | 0.56 (0.558–0.563) **BEHIND** | 364 | 0.55 (0.549–0.554) **BEHIND** |
| 0.5B | decode at 128, tok/s | 429.4 | 402.4 | 1.07 (1.063–1.072) **AHEAD** | 384.3 | 1.12 (1.115–1.118) **AHEAD** |
| 1.5B | decode at 128, tok/s | 268.1 | 238.1 | 1.13 (1.125–1.147) **AHEAD** | 237.6 | 1.13 (1.127–1.132) **AHEAD** |
| 7B | decode at 128, tok/s | 82.1 | 79.3 | 1.04 (1.034–1.045) **AHEAD** | 79.0 | 1.04 (1.039–1.039) **AHEAD** |
| gemma3-1b | decode at 128, tok/s | 244.3 | 230.1 | 1.06 (1.060–1.063) **AHEAD** | 224.0 | 1.09 (1.083–1.095) **AHEAD** |
| phi3-mini | decode at 128, tok/s | 137.6 | 131.2 | 1.05 (1.049–1.049) **AHEAD** | 131.5 | 1.05 (1.046–1.048) **AHEAD** |
| Gemma 4 26B-A4B | decode at 128, tok/s | 48.1 | 30.5 | 1.57 (1.537–1.581) **AHEAD** | | not measured |
| 0.5B | decode at 128, tok/s, sampled | 420.6 | 402.6 | 1.04 (1.044–1.045) **AHEAD** | 385.0 | 1.09 (1.091–1.094) **AHEAD** |
| phi3-mini | decode at 128, tok/s, sampled | 136.8 | 130.8 | 1.04 (1.045–1.045) **AHEAD** | 131.3 | 1.04 (1.040–1.041) **AHEAD** |
| phi3-mini | decode at 1,024, tok/s | 109.3 | 108.9 | 1.00 (1.002–1.005) **LEVEL** | 109.4 | 1.00 (0.997–0.999) **LEVEL** |
| 0.5B | decode at 3,900, tok/s | 352.7 | 380.7 | 0.93 (0.925–0.930) **BEHIND** | 362.5 | 0.97 (0.973–0.975) **LEVEL** |
| 1.5B | decode at 3,900, tok/s | 227.9 | 221.0 | 1.03 (1.031–1.033) **AHEAD** | 218.7 | 1.04 (1.042–1.043) **AHEAD** |
| 7B | decode at 3,900, tok/s | 72.6 | 75.6 | 0.96 (0.959–0.960) **BEHIND** | 75.2 | 0.97 (0.965–0.967) **BEHIND** |
| gemma3-1b | decode at 3,900, tok/s | 198.2 | 225.9 | 0.88 (0.876–0.878) **BEHIND** | 221.6 | 0.89 (0.893–0.897) **BEHIND** |

**RTX 2070 SUPER, `--quant int4`:**

| model | cell | goinfer | Ollama 0.40.25 | ratio | llama.cpp v1.2.0 | ratio |
|---|---|---:|---:|---|---:|---|
| 0.5B | first token, 512 tokens, ms | 23.9 | 34.2 | 1.44 (1.363–1.517) no graded claim | 37.2 | 1.57 (1.446–1.784) no graded claim |
| 1.5B | first token, 512 tokens, ms | 55.6 | 68.4 | 1.24 (1.217–1.278) no graded claim | 72.8 | 1.31 (1.282–1.424) no graded claim |
| 7B | first token, 512 tokens, ms | 244 | 250 | 1.03 (1.020–1.054) no graded claim | 268 | 1.10 (1.083–1.108) **AHEAD** |
| gemma3-1b | first token, 512 tokens, ms | 47.6 | 61.5 | 1.28 (1.268–1.420) no graded claim | 63.0 | 1.32 (1.306–1.456) no graded claim |
| 0.5B | first token, 3,900 tokens, ms | 232 | 240 | 1.03 (1.016–1.037) no graded claim | 237 | 1.02 (0.997–1.030) **LEVEL** |
| 1.5B | first token, 3,900 tokens, ms | 433 | 562 | 1.29 (1.266–1.301) **AHEAD** | 546 | 1.26 (1.226–1.269) **AHEAD** |
| 7B | first token, 3,900 tokens, ms | 1,843 | 2,024 | 1.10 (1.084–1.106) **AHEAD** | 1,983 | 1.08 (1.061–1.078) **AHEAD** |
| gemma3-1b | first token, 3,900 tokens, ms | 317 | 369 | 1.16 (1.158–1.168) **AHEAD** | 364 | 1.15 (1.136–1.150) **AHEAD** |
| 0.5B | decode at 128, tok/s | 536.7 | 402.4 | 1.33 (1.332–1.334) **AHEAD** | 384.3 | 1.40 (1.390–1.396) **AHEAD** |
| 1.5B | decode at 128, tok/s | 264.8 | 238.1 | 1.11 (1.109–1.113) **AHEAD** | 237.6 | 1.11 (1.094–1.115) **AHEAD** |
| 7B | decode at 128, tok/s | 82.7 | 79.3 | 1.04 (1.039–1.044) **AHEAD** | 79.0 | 1.05 (1.033–1.047) **AHEAD** |
| gemma3-1b | decode at 128, tok/s | 294.6 | 230.1 | 1.28 (1.280–1.281) **AHEAD** | 224.0 | 1.31 (1.309–1.321) **AHEAD** |
| 0.5B | decode at 128, tok/s, sampled | 523.7 | 402.6 | 1.30 (1.299–1.302) **AHEAD** | 385.0 | 1.36 (1.358–1.361) **AHEAD** |
| 0.5B | decode at 3,900, tok/s | 422.7 | 380.7 | 1.11 (1.109–1.110) **AHEAD** | 362.5 | 1.17 (1.162–1.167) **AHEAD** |
| 1.5B | decode at 3,900, tok/s | 225.2 | 221.0 | 1.02 (1.019–1.019) **LEVEL** | 218.7 | 1.03 (1.029–1.031) no graded claim |
| 7B | decode at 3,900, tok/s | 73.1 | 75.6 | 0.97 (0.967–0.967) **BEHIND** | 75.2 | 0.97 (0.972–0.974) **LEVEL** |
| gemma3-1b | decode at 3,900, tok/s | 230.0 | 225.9 | 1.02 (1.018–1.019) **LEVEL** | 221.6 | 1.04 (1.038–1.041) **AHEAD** |

**RTX 2070 SUPER, Qwen3.6-35B-A3B at `int4` in one conversation, context 32,768, against llama.cpp v1.2.0,** seconds a request, two passes each:

| request | goinfer | llama.cpp | ratio |
|---|---|---|---|
| a 16,375-token prompt, one token out | 44.95, 44.89 | 52.67, 52.59 | 1.17 **AHEAD** |
| 8,178 tokens added, one token out | 24.54, 24.47 | 27.42, 27.38 | 1.12 **AHEAD** |
| 2,070 tokens added, one token out | 6.61, 6.59 | 7.11, 7.09 | 1.08 **AHEAD** |
| the same prompt again, 64 tokens out | 2.57, 2.56 | 1.80, 1.79 | 0.70 **BEHIND** |

**From the TL;DR: the CUDA rows.**

| surface | setting | readings (goinfer ÷ peer) | date & build | source |
|---|---|---|---|---|
| **CUDA decode, short context** (RTX 2070 SUPER 8 GB) | default (`q4k`), depth 128, greedy vs Ollama 0.40.25 / llama.cpp v1.2.0 | 0.5B 1.07× / 1.12× (AHEAD) · 1.5B 1.13× / 1.13× (AHEAD) · 7B 1.04× / 1.04× (AHEAD) · gemma3-1b 1.06× / 1.09× (AHEAD) · phi3-mini 1.05× / 1.05× (AHEAD) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **CUDA decode, short context** (RTX 2070 SUPER 8 GB) | `--quant int4`, depth 128, greedy vs Ollama 0.40.25 / llama.cpp v1.2.0 | 0.5B 1.33× / 1.40× (AHEAD) · 1.5B 1.11× / 1.11× (AHEAD) · 7B 1.04× / 1.05× (AHEAD) · gemma3-1b 1.28× / 1.31× (AHEAD) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **CUDA decode, deep context** (RTX 2070 SUPER 8 GB) | default (`q4k`), depth 3,900 (`phi3-mini` at 1,024), greedy vs Ollama 0.40.25 / llama.cpp v1.2.0 | 0.5B 0.93× / 0.97× (BEHIND / LEVEL) · 1.5B 1.03× / 1.04× (AHEAD) · 7B 0.96× / 0.97× (BEHIND) · gemma3-1b 0.88× / 0.89× (BEHIND) · phi3-mini@1024 1.00× / 1.00× (LEVEL) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **CUDA decode, deep context** (RTX 2070 SUPER 8 GB) | `--quant int4`, depth 3,900, greedy vs Ollama 0.40.25 / llama.cpp v1.2.0 | 0.5B 1.11× / 1.17× (AHEAD) · 1.5B 1.02× / 1.03× (LEVEL / no claim) · 7B 0.97× / 0.97× (BEHIND / LEVEL) · gemma3-1b 1.02× / 1.04× (LEVEL / AHEAD) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **CUDA prefill (TTFT)** (RTX 2070 SUPER 8 GB) | default (`q4k`), 512 tokens vs Ollama 0.40.25 / llama.cpp v1.2.0 | 0.5B 0.68× / 0.74× (no claim) · 1.5B 0.85× / 0.91× (no claim) · 7B 0.78× / 0.83× (BEHIND) · gemma3-1b 0.66× / 0.68× (BEHIND) · phi3-mini 0.92× / 0.92× (no claim) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **CUDA prefill (TTFT)** (RTX 2070 SUPER 8 GB) | default (`q4k`), 3,900 tokens (`phi3-mini` at 1,024) vs Ollama 0.40.25 / llama.cpp v1.2.0 | 0.5B 0.57× / 0.56× (BEHIND) · 1.5B 0.95× / 0.93× (BEHIND) · 7B 0.86× / 0.84× (BEHIND) · gemma3-1b 0.56× / 0.55× (BEHIND) · phi3-mini@1024 0.90× / 0.89× (no claim) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **CUDA prefill (TTFT)** (RTX 2070 SUPER 8 GB) | `--quant int4`, 512 tokens vs Ollama 0.40.25 / llama.cpp v1.2.0 | 0.5B 1.44× / 1.57× (no claim) · 1.5B 1.24× / 1.31× (no claim) · 7B 1.03× / 1.10× (no claim / AHEAD) · gemma3-1b 1.28× / 1.32× (no claim) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **CUDA prefill (TTFT)** (RTX 2070 SUPER 8 GB) | `--quant int4`, 3,900 tokens vs Ollama 0.40.25 / llama.cpp v1.2.0 | 0.5B 1.03× / 1.02× (no claim / LEVEL) · 1.5B 1.29× / 1.26× (AHEAD) · 7B 1.10× / 1.08× (AHEAD) · gemma3-1b 1.16× / 1.15× (AHEAD) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **26B MoE on an 8 GB card** | all-experts-on-GPU int4 sidecar vs CPU-offload Q4_K_M, ctx 2,048 vs Ollama 0.40.25 | decode@128 1.57× (AHEAD) · TTFT@512 0.70× (BEHIND) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |
| **35B MoE conversation on 8 GB** | Qwen3.6-35B-A3B 4-turn conversation vs llama.cpp v1.2.0 | r1 (16,375 tok) 1.17× (AHEAD) · r2 1.12× (AHEAD) · r3 1.08× (AHEAD) · r4 (repeat) 0.70× (BEHIND) | 2026-12-23, `4169173a6` (post-v0.27.0) | §B18; [`measurements/peer-refresh-post-v0.27.0-2026-12/README.md`](measurements/peer-refresh-post-v0.27.0-2026-12/README.md) |

**From the TL;DR: the one-line reading's CUDA sentences.**

**On an RTX 2070 SUPER at its defaults** it decodes faster than Ollama and llama.cpp after a
short prompt on all five dense models read (1.04–1.13×), and after 3,900 tokens only on the 1.5B; its first token is behind them, or has no graded claim, in every
cell. With `--quant int4` it leads on short-prompt decode by 1.04–1.40× on the four models read, and on the first token after 3,900 tokens on the 1.5B, 7B and gemma3-1b (1.08–1.29×).

**From the TL;DR: the lane paragraph's CUDA sentences.**

> faster or at parity on most surfaces. The GPU backends are the exception on decode: against current peers (2026-12-23, §B18) the cgo-free CUDA backend is
> ahead of Ollama and llama.cpp at depth 128 on all five dense models read, and Metal is ahead of both on the 1.5B and 7B and mixed against mlx-lm.

---

## The TL;DR's peer rows, as they stood until 2026-12-23

Moved verbatim when the rows were read again (`benchmarks.md` §B16 to §B18). Section numbers in the text are `benchmarks.md`'s. The 2,048- and 8,000-token depths, the
2026-10 like-for-like sampling configurations and the 2026-11 llama.cpp `a37cc46` pairs were not read again.

| | verdict | source |
|---|---|---|
| **CUDA decode, short context** (≤512 tok) | **Re-anchored 2026-11-19/20 at driver `595.112.07`** (pre-registered; goinfer `e29da447`, Ollama 0.32.5, llama.cpp `a37cc46`, depth 128, 3 pairs per cell, every arm sent the same seed, context and sampling fields, matched 4-bit quants; cells a and f): **against Ollama, greedy 0.5B AHEAD 1.94×; the 1.5B / 7B at the int8-head default (re-measured 2026-11-20, `48d15271c`) AHEAD 1.42× / 1.14× (259.8 / 82.1 tok/s; with `--embed-int4=true` 1.51× / 1.19×); on 0.5B / gemma3-1b / phi3-mini, greedy 1.95× / 1.91× / 0.91×, the shared preset (0.8 / 40 / 0.9) 1.89× / 1.84× / 0.90×, no truncation 2.40× / 2.36× / 0.93×, and top-p 0.95 (re-graded after the 09-30 fix) 2.89× on the 0.5B and 0.95× on phi3-mini; phi3-mini is BEHIND in every config. Against llama.cpp `a37cc46`: greedy 0.5B AHEAD 1.36×, the 1.5B / 7B at the int8-head default AHEAD 1.12× / 1.04× (with `--embed-int4=true` 1.20× / 1.09×), gemma3-1b AHEAD in every config (1.32–1.88×), phi3-mini BEHIND (0.88–0.91×).** *Earlier readings, each superseded by the next:* **Like for like, 2026-10-17 (§B11; every arm got the same seed, context and sampling fields, with matched 4-bit quants; depth 128, 0.5B / gemma3-1b / phi3-mini): greedy 1.33× / 1.33× / 0.90× against Ollama and 0.94× / 0.95× / 0.89× against llama.cpp; the shared preset (0.8 / 40 / 0.9) 1.31× / 1.27× / 0.90× and 0.92× / 0.91× / 0.88×; no truncation 1.65× / 1.64× / 0.92× and 0.98× / 0.97× / 0.89×.** **Pre-registered peer sweep, re-run 2026-09-29 at `754f12d3` (cell a, Ollama v0.32.5 at its defaults, 3 pairs per cell): goinfer AHEAD at depth 128 on all three — 0.5B 1.40×, 1.5B 1.47×, 7B 1.18×.** Against llama.cpp `427291b`: 1.5B ahead 1.19×, 7B ahead 1.09×, 0.5B level 0.98×. **Sampled (cell f):** 0.5B at t=0.8 / top-p 0.95 is BEHIND 0.92× (was AHEAD 1.19× on 09-25): a regression in goinfer's top-p path from `7a44a58e` (MC3 on CUDA switched the device top-K path off for every top-p request), bisected and **fixed 2026-09-30**: the fix decodes 347.0 against the regressed build's 246.0 tok/s and 351.2 against `411e7fc4`'s 319.7, with the same output text ([`measurements/topp-regression-2026-09-30.md`](measurements/topp-regression-2026-09-30.md)). The cell itself is re-graded at the next sweep. Supersedes 09-25's 1.27× / 1.30× / 7B void and §B8's 1.24× / 1.13× / 1.00× | [`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md) cells a, f; earlier: [`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md) cells a, f; §B8 |
| **CUDA decode, deep context** (2048+) | **At the int8-head default (re-measured 2026-11-20, `48d15271c`), 1.5B / 7B: 2048, 1.31× / 1.07×; 3900, 1.25× / 1.04×; 8000, 1.18× / **LEVEL 0.98×**, all AHEAD but that one; against llama.cpp `a37cc46` the 1.5B ahead 1.07× at 2048, AMBIGUOUS-HIGH 1.03× at 3900 and **BEHIND 0.95× at 8000**, the 7B LEVEL 0.99× at 2048 and **BEHIND 0.97× / 0.91× at 3900 / 8000**.** **Re-anchored 2026-11-19/20 (cell a; the 1.5B and 7B with `--embed-int4=true`, the then default): AHEAD of Ollama in 7 of the 9 deep cells, LEVEL in one, one VOID:** 2048, 1.67× / 1.38× / 1.11×; 3900, 1.59× / 1.32× / 1.08×; 8000, 0.5B **VOID** (goinfer's greedy reply ended at 8 of 64 tokens on the filler prompt: the int4 head's first-token distribution is near-flat there, issue #1160), 1.5B 1.23×, 7B **LEVEL 1.02×** (was AHEAD 1.05×) (0.5B / 1.5B / 7B). Against llama.cpp `a37cc46`: the 0.5B ahead 1.21× / 1.15× at 2048 / 3900, the 1.5B ahead 1.12× / 1.09× and level at 8000, the 7B ahead 1.03× at 2048, level at 3900 and **BEHIND 0.95× at 8000**. *Earlier:* **goinfer AHEAD of Ollama in all 9 deep cells** (2026-09-29, flash-decode on by default): 2048 — 1.23× / 1.34× / 1.13×; 3900 — 1.27× / 1.29× / 1.10×; 8000 — 1.34× / 1.20× / 1.05× (0.5B / 1.5B / 7B). goinfer still loses more per token of depth than Ollama on the 7B, so its margin narrows from 1.18× to 1.05×. Against llama.cpp: the 1.5B ahead to 3900 (1.08–1.11×) and level at 8000; the 7B ahead at 2048 (1.05×), AMBIGUOUS-HIGH at 3900, level at 8000; **the 0.5B behind at 2048 / 3900 (0.89× / 0.93×)** and level at 8000. Supersedes 09-25's 10 of 12 level-or-ahead (7B @8000 then LEVEL 0.99×) | [`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md) cell a; earlier: [`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md) cell a |
| ↳ *controls* | **Re-anchored 2026-11-19/20 (cell b): gemma3-1b AHEAD 1.91× at depth 128 and 1.53× at 3900; phi3-mini (`q4k`) BEHIND 0.91× / 0.79× (114.4 vs 126.0 and 59.1 vs 74.4 tok/s); against llama.cpp `a37cc46`, gemma3-1b AHEAD 1.35× / 1.09× and phi3-mini BEHIND 0.88× / 0.78×.** *Earlier (2026-09-29):* gemma3-1b (windowed) **AHEAD 1.39× at depth 128 and 1.36× at 3900** (both valid now; the 09-25 depth-128 void was a near-tie early stop, see Methodology, "A reply that ends early"). **phi3-mini is BEHIND both peers at its real default** (`--quant q4k`, per-32 activations, with its chat template, CUDA-resident): **0.90× at depth 128** (112.6 vs Ollama 125.8 tok/s) and **0.72× at 3900** (53.4 vs 74.4); against llama.cpp 0.88× / 0.71×. This is the first like-for-like Phi-3 row: 09-25's "ahead 1.14×" compared a raw completion with junk-quantized output and is **withdrawn**. At `q4k` Phi-3's batched prefill declines to the sequential path, which this decode-only rate excludes. Cell b, 2026-09-29 | [`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md) cell b; earlier: [`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md) cell b |
| **Prefill** | **CUDA TTFT at the int8-head default (re-measured 2026-11-20, `48d15271c`, 1.5B): 4.69× at K=512 and 1.44× at K=3900 (every pair ≥ 1.371), both AMBIGUOUS-HIGH on Ollama's own spread (13.7% / 6.9%); the head does not touch prefill. Re-anchored 2026-11-19 (cell d, 1.5B, 6 unique-prefix requests, `--embed-int4=true`): goinfer 93.2 vs Ollama 423.6 ms (medians) at K=512 (4.59×) and 671.5 vs 959.6 ms at K=3900 (1.43×, every pair ≥ 1.378), both AMBIGUOUS-HIGH: Ollama's own spread (17.2% / 5.8%) caps them.** The cell started at load 1.95, inside the void rule's cap of 8.0 (the TTFT harness has no load cap of its own; [`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md), night 1). *Earlier:* **CUDA TTFT, pre-registered, re-run 2026-09-29 (cell d, 1.5B, 6 unique-prefix requests): goinfer 95.4 vs Ollama 425.5 ms (medians) at K=512 (4.29×, AMBIGUOUS-HIGH: Ollama's own 17.9% spread caps it) and 965.1 vs 938.2 ms at K=3900 (0.97×, AMBIGUOUS-LOW: Ollama's 6.6% spread).** 09-25 read 88 vs 445 ms (4.99×) and 955 vs 972 ms (1.02×), both AMBIGUOUS-HIGH. [`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md) cell d. Repeats the 2026-09-21 re-measure (`measurements/peer-prefill-cuda-2026-09-21.md`: 88 vs 444 ms, 955 vs 951 ms). Throughput (per-interval marginal, the fit is invalid for goinfer) — Ollama still 1.4–2.2× ahead as of 2026-09-21. Between 2026-09-10 and 2026-09-21 every prompt over 512 tokens ran on the slow kernels (chunk-demotion bug, 3.5× slower at K=3900, fixed same day) and a 128-row attention tile added 1.5× at K=3900 (`measurements/prefill-chunk-demotion-2026-09-21.md`, `measurements/attn-fused-tile128-default-2026-09-21.md`). The 2026-09-05 tensor-core record: `attn_fused` + `gemm_w4a8_mma` are **default ON above a 512-token prompt floor** (`GOINFER_CUDA_FAST_PREFILL=0` opts out; short prompts stay exact because the §3 fidelity gate fails at K=256 and passes at 512/1024/3900); goinfer's marginal still RISES with K where Ollama's is flat — the residual O(K²) term. Pre-2026-09-05 rows measured the exact path; set `=0` to reproduce them | [`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md) cell d; §B2, `measurements/prefill-l2l3-phase{1,2,3,4}-2026-09-05.md` |
| **26B MoE on an 8 GB card** | **Re-anchored 2026-11-20 (cell c, ctx 2048): goinfer AHEAD of Ollama 2.27× (50.2 vs 22.2 tok/s; runs 50.3 / 50.2 / 50.1, spread 0.4%), its C′ expert cache at 41 slots a layer; llama.cpp not measured (3 swap voids in a row). Still an architecture comparison (int4 `.giw` against Q4_K_M).** *Earlier:* **both engines run it; goinfer is faster, graded AMBIGUOUS-HIGH.** Cell c, re-run 2026-09-29, ctx 2048: goinfer, keeping **every expert on the GPU** (host↔VRAM streaming, with the DMA overlap), **39.3 tok/s** (median; runs 39.4 / 39.3 / 37.3); Ollama, offloading to CPU, **22.3** (median r **1.76×**, every pair above 1.67); llama.cpp 27.7 (1.42×). goinfer's own run-to-run spread (5.3%) is over the 5% cap set before the run, so the cell is not graded AHEAD. Different checkpoints (int4 `.giw` vs Q4_K_M) and a different architecture: an architecture comparison, not like-for-like. Supersedes 09-25's 40.2 tok/s (AHEAD 1.82×), §B4.1's 16.1 / 17.6 tok/s and the "Ollama faster (~24.5)" reading | [`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md) cell c; earlier: [`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md) cell c; §B4.1 |
| **Apple Silicon Metal prefill** | **v0.27.0, 2026-12-15 (§B15), against Ollama 0.40.22 / llama.cpp v1.1.1 / mlx-lm 0.32.2, at K = 3900: 0.5B 1.23× / 1.25× (AHEAD) / 0.95× (no graded claim), 1.5B 1.09× / 1.11× (AHEAD) / 0.92× (BEHIND); at K = 512 no graded claim, on goinfer's own spread.** **phi3-mini (`q4k`), 2026-12-18, goinfer `eea78d101` (after v0.27.0, not the release): BEHIND Ollama 0.40.22 and llama.cpp v1.1.1 at K = 512, 0.70× / 0.71× (1,866 ms against 1,307 and 1,330); at K = 3900 a reading with no graded claim, 24.7 s against 11.3 and 11.7 (§B13).** **Short prompts, 2026-10-05 (`93d586af`, the 1.5B, K = 32–256): goinfer is ahead of Ollama and of mlx-lm in every pair; graded AHEAD at K = 256 (1.06× / 1.04×) and AMBIGUOUS-HIGH at K = 32–128 (1.42–1.71× Ollama), where goinfer's own run-to-run spread caps the grade** ([`measurements/metal-audit-2026-10/night-2026-10-05/shortk-ttft-cells.txt`](measurements/metal-audit-2026-10/night-2026-10-05/shortk-ttft-cells.txt); § "Metal short-prompt prefill floor"). **Long prompts, re-run 2026-10-06 at `52024b37` (6 requests per point, graded per pair): LEVEL with Ollama at K = 3900 (0.978, pairs 0.977–0.979) and AMBIGUOUS-HIGH at K = 512 (1.092, capped by goinfer's 11.3% spread); against mlx-lm, BEHIND at K = 3900 (0.901) and AMBIGUOUS-HIGH at K = 512 (1.048)** ([`measurements/peer-refresh-2026-10-06.md`](measurements/peer-refresh-2026-10-06.md)). *Before it:* **pre-registered peer sweep, re-run 2026-09-30 at `754f12d3` (cell h, Ollama v0.32.5, 6 requests per point, `--embed-int4=false`): TTFT LEVEL at K=3900 (0.983; 4256.6 vs 4184.8 ms medians, all six pairs 0.976–0.985) and AMBIGUOUS-HIGH at K=512 (median 1.037, capped by goinfer's 11.4% spread)** — after R19's prefill attention (2026-09-27); [`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md), MacBook results. Earlier, R16's GEMM redesign, measured through serve 2026-09-25: TTFT 1.05× behind Ollama v0.32.5 at K=512 (613 vs 584 ms, paired r 0.950) and 1.96× behind at K=3900 (8.28 vs 4.23 s, r 0.511)** — from 2.65× / 4.18× behind the same morning (peer-claim cell h). The prefill GEMM is 3.23× faster and bit-identical to the kernel it replaced; K=512 is short of level by 2–4%, and the K=3900 remainder is attention, which this change does not touch | [`measurements/metal-prefill-gemm-s2-2026-09-25.md`](measurements/metal-prefill-gemm-s2-2026-09-25.md); peer-claim cell h |
| **Apple Silicon CPU prefill** | **Re-measured 2026-12-03 (M1 Pro, goinfer `0b4f121c5`, aikit v1.86.0, 6 requests a cell), goinfer's speed ÷ Ollama's: 0.5B 1.09× at K=512 (AMBIGUOUS, goinfer's spread 7.3%) and 1.12× (AHEAD) at K=3900; 1.5B 1.29× at K=512 (AMBIGUOUS, spread 15.3%; every pair ahead) and 1.55× (AHEAD) at K=3900. phi3-mini and llama.cpp were not measured by this harness; the decode harness's first request puts llama.cpp ahead on all three models (derived, not graded).** *Earlier (2026-09-05, as time, so above 1 is behind):* **vs Ollama: 1.54× behind at K=512, reaching 0.91× (AHEAD) at K=3900; whole-curve marginal ratio 0.86×, goinfer faster** — aikit v1.34.0's S-01 int4 tile roughly doubled it (67.6→141.7 tok/s at K=512, measured pre/post on one box). Supersedes the 2026-09-01 row of 2.98×/1.80×, which the pre-tile arm reproduced to within 4% | [`measurements/ks0-m1pro-peers-2026-12-03/README.md`](measurements/ks0-m1pro-peers-2026-12-03/README.md); earlier: §A |
| **Apple Silicon CPU decode** | **Re-measured 2026-12-03 (M1 Pro, goinfer `0b4f121c5`, 4 runs an engine), against Ollama 0.32.5 / llama.cpp `a37cc46`: at depth 128, 0.5B 1.21× (AHEAD) / 0.79×, 1.5B 0.82× / 0.69×, phi3-mini 0.47× / 0.37× (both AMBIGUOUS on the peers' spread, every pair behind); at 3,900, 0.5B 0.69× / 0.55×, 1.5B 0.88× / 0.57× (the latter AMBIGUOUS, every pair behind), phi3-mini 0.56× / 0.46×. BEHIND where not marked.** *Earlier:* **Pre-registered peer sweep 2026-09-25 (cell i, depth 128, 3 pairs): 0.5B AMBIGUOUS-LOW against Ollama — goinfer 109 tok/s steady, Ollama 125 then 94 and 93 (30.8% spread caps the cell; pairs 0.874 / 1.166 / 1.168) — and BEHIND llama.cpp 0.3.0 (0.84×); 1.5B VOID** (goinfer ended its reply at 58 of 64 tokens, under the 95% gate; raw 0.80× Ollama, ungraded). Supersedes the 2026-09-17 0.67×/0.65×. `int4` is the right default there | [`measurements/ks0-m1pro-peers-2026-12-03/README.md`](measurements/ks0-m1pro-peers-2026-12-03/README.md); earlier: [`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md) cell i; §A, "Re-run 2026-09-17 — MacBook" |
| **Apple Silicon Metal decode** | **v0.27.0, 2026-12-15 (§B15), greedy, depth 128 / 3900: against Ollama 0.40.22, 0.5B 1.26× (AHEAD) / 1.01× (LEVEL), 1.5B 1.08× / 1.03× (AHEAD); against llama.cpp v1.1.1, 0.5B 1.35× / 1.13×, 1.5B 1.16× / 1.28× (AHEAD); against mlx-lm 0.32.2, 1.5B 0.88× (no graded claim, every pair behind) / 0.88× (BEHIND), the 0.5B not graded on mlx-lm's spread.** **Like for like, 2026-10-17/18 (§B11, depth 128): against Ollama, 0.5B / 1.5B / 7B, greedy 1.37× / 1.10× / 1.20×, the shared preset 1.19× / 1.02× / 1.17×, no truncation 1.50× / 1.15× / 1.22×; against mlx-lm's single-request path, 1.5B / 7B, greedy 0.67× / 0.74×, the preset 0.71× / 0.76×, no truncation 0.69× / 0.75×. phi3-mini (`q4k`), greedy, 2026-12-18, goinfer `eea78d101` (after v0.27.0, not the release): BEHIND Ollama 0.40.22, 0.89× / 0.86× at depth 128 / 3900, and llama.cpp v1.1.1, 0.89× / 0.87× (§B13).** *Earlier readings:* **the 2026-10-04 peer refresh after the Metal audit (main `a845af18`, same-session `bench_peer.py`, greedy): goinfer is ahead of Ollama 0.32.5 in all 12 cells: 0.5B 1.40× / 1.24× / 1.13×, 1.5B 1.11× / 1.07× / 1.05×, 7B 1.23× / 1.15× / 1.12× at depth 128 / 2048 / 3900. mlx-lm 0.31.3 (a different 4-bit quantisation) is ahead of goinfer: 1.5B 0.86× / 0.87× / 0.89×, 7B 0.84× / 0.79× / 0.77×.** The details are in this row's last update, below. phi3-mini's 0.94× is from 2026-09-17, before every Metal decode change since, and is superseded by the 2026-12-18 reading above: its 2026-10-06 re-run was void, because at int8int8 (the harness's Phi-3 default, per-32 activations) goinfer does not take Phi-3 onto Metal at all and decodes it on the CPU ([`measurements/peer-refresh-2026-10-06.md`](measurements/peer-refresh-2026-10-06.md)). *History, each superseded by the next update:* **Pre-registered re-run 2026-09-30 at `754f12d3` (cell g, PARTIAL): 0.5B @128 AHEAD 1.296× (188.8 vs 145.5 tok/s); the other eight cells were refused on load and are owed** ([`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md), MacBook results). Before it, the **pre-registered peer sweep 2026-09-25 (cell g, Ollama v0.32.5 at its defaults, 3 pairs per cell): AHEAD only at 0.5B, depth 128 (1.18×); BEHIND at every 2048 and 3900 cell — 0.75× / 0.70× / 0.71× at 2048 and 0.58× / 0.61× / 0.61× at 3900 (0.5B / 1.5B / 7B); 1.5B and 7B at depth 128 VOID** (an engine ended its reply under 95% of the tokens; raw 0.85× / 0.86×, ungraded). llama.cpp 0.3.0 reads the same way: ahead 1.09× at 0.5B @128, behind 0.54–0.70× at depth. Supersedes the short-context 0.86×/0.86×/1.08× and the depth-curve readings below (the 1.5B @3900 gap is unchanged at 0.61×, i.e. the 1.64× behind after `attention_fa`). phi3-mini's 0.94× (2026-09-17) was not re-measured then (the Mac's `p3m` tag is the same weights); it is superseded by §B13, 2026-12-18. **Update, same day, after R17 shipped the block decode-attention kernel** (`7df881f5`, a same-session interleaved A/B, NOT the pre-registered sweep): at depth the new build is **1.18–1.41× the previous one** end to end. Against Ollama the **1.5B is 0.86× at 2048 and 0.87× at 3900** (was 0.70× / 0.61×) and the **7B is 0.81× at 3900** (was 0.61×). The depth-128 control ties new with old (0.98× / 1.00×). 7B @2048 against Ollama is not graded: Ollama read 20% below its own morning value. **Update 2026-09-26, after R18 shipped the rows-per-simdgroup decode GEMVs** (`8b04964a`, bit-identical; a same-session interleaved A/B, NOT the pre-registered sweep; Ollama v0.32.5, greedy, 3 runs × 8 × 64 tokens, idle-gated per cell): the new build is **1.12–1.14× the previous one on the 1.5B and 1.23–1.27× on the 7B**. Against Ollama the **1.5B is 0.99× / 0.97× / 0.96×** at 128 / 2048 / 3900 (the previous build 0.87× / 0.86× / 0.86×), and the **7B is AHEAD at every depth, 1.11× / 1.05× / 1.02×** (was 0.88× / 0.84× / 0.83×). **Update, same evening, after R18b** (`c5d7e310`, the rows kernels in MLX's masked half-staged form, bit-identical; the same protocol): **goinfer is AHEAD of Ollama in all six 1.5B and 7B cells**. The 1.5B reads **1.06× / 1.04× / 1.03×** at 128 / 2048 / 3900 and the 7B **1.19× / 1.11× / 1.06×**, 1.06–1.09× the R18 build. The 0.5B was not in these A/Bs: at 2048 and 3900 its latest reading is still the 09-25 sweep's 0.75× / 0.58× (it does not reach the block kernel; B-D01, `docs/audit-metal-2026-09-30.md`) | [`measurements/peer-claim-2026-09-25.md`](measurements/peer-claim-2026-09-25.md) cell g; depth curve §B3; R17 update: [`measurements/metal-decode-attn-r17-2026-09-25.md`](measurements/metal-decode-attn-r17-2026-09-25.md) "End to end against Ollama"; R18 update: [`measurements/metal-decode-gemv-r18-2026-09-26.md`](measurements/metal-decode-gemv-r18-2026-09-26.md) "End to end against Ollama"; R18b update: [`measurements/metal-decode-gemv-r18b-2026-09-26.md`](measurements/metal-decode-gemv-r18b-2026-09-26.md) "End to end against Ollama"; **Update 2026-10-02, T1.11 + T1.14 of the Metal audit** (main `71812d57` as shipped, same-session `bench_peer.py` sweep: MacBook Pro M1 Pro 16 GB, macOS 26.6.2, q4_k_m from `~/models`, greedy, 3 runs × 8 × 64 tokens, the darwin instant idle gate, no thermal warning, Ollama 0.32.5, mlx-lm 0.31.3 on mlx-community 4-bit): against Ollama the **0.5B is 1.14× / 0.80× / 0.57×** at 128 / 2048 / 3900 (it does not reach the block attention kernel), the **1.5B 1.06× / — / 1.03×** (2048 not quoted: Ollama spread 15% across runs) and the **7B 1.21× / 1.10× / 1.07×**. Against mlx-lm, a different quantisation: **1.5B 0.83× / 0.85× / 0.89×, 7B 0.83× / 0.83× / 0.74×**. Raw: [`measurements/metal-audit-2026-10/night-2026-10-02/peer-b.json`](measurements/metal-audit-2026-10/night-2026-10-02/peer-b.json); **Update 2026-10-05, the peer refresh after the Metal audit's phase 3** (main `a845af18` as shipped, a clean tree, with the serve chain, B-P01/B-P02, D-B04, E-P05/E-P02/E-P08 and native int8; same-session `bench_peer.py` sweep, the night of 2026-10-04 23:28–23:54 PDT: MacBook Pro M1 Pro 16 GB, macOS 26.6.2, q4_k_m from `~/models`, greedy and T = 1.0 untruncated, 3 runs × 8 × 64 tokens, the darwin instant idle gate, no thermal warning in any cell, Ollama 0.32.5, mlx-lm 0.31.3 on mlx-community 4-bit; every goinfer cell `metal-resident (int4)`): **goinfer is ahead of Ollama in all 12 cells**. The **0.5B is 1.40× / 1.24× / 1.13×** at 128 / 2048 / 3900 (was 1.14× / 0.80× / 0.57×: B-P01's block kernel now reaches it), the **1.5B 1.11× / 1.07× / 1.05×** and the **7B 1.23× / 1.15× / 1.12×**; at T = 1.0, depth 128, 1.42× / 1.11× / 1.24×. *Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like. Re-measured on 2026-10-17, like for like: §B11 ([`measurements/peer-notrunc-2026-10-17.md`](measurements/peer-notrunc-2026-10-17.md)).* goinfer reads 203.9 / 94.1 / 30.8 tok/s at depth 128 greedy. Against mlx-lm, a different quantisation: **1.5B 0.86× / 0.87× / 0.89×, 7B 0.84× / 0.79× / 0.77×** (0.88× / 0.82× at T = 1.0). *Sampled with no top_k/top_p sent; each peer used its own defaults, so this is not like for like. Re-measured on 2026-10-17, like for like: §B11 ([`measurements/peer-notrunc-2026-10-17.md`](measurements/peer-notrunc-2026-10-17.md)).* Raw: [`measurements/metal-audit-2026-10/night-2026-10-04c/peer-refresh.json`](measurements/metal-audit-2026-10/night-2026-10-04c/peer-refresh.json), tabulated in `peer-refresh-cells.txt` beside it; pre-registration: `docs/completed/task-metal-audit-2026-10.md`, "Peer refresh" |

**From the TL;DR: the note of 2026-11-20 on the int8 output head.**

> **2026-11-20: the default output head changed, and the moved rows are re-measured.** From that date a default `--quant int4` load
> of a model of 1B parameters or more keeps the int8 LM head (owner decision on issue #1160; [`quantization.md`](quantization.md)
> § "`--embed-int4`"). The 1.5B and 7B cells of the nobara re-anchor (a, d, e) were re-measured at the new default the same day
> ([`measurements/peer-reanchor-2026-11-19/int8head-2026-11-20/README.md`](measurements/peer-reanchor-2026-11-19/int8head-2026-11-20/README.md), main `48d15271c`, all three engines in one session), and the rows below lead with them. Their int4-head readings
> stay beside them as measurements of `--embed-int4=true`. Not affected: the 0.5B and gemma3-1b (under 1B parameters), phi3-mini at
> `q4k` (int8 head whatever the flag), and the 26B (a prebuilt `.giw`).

**From the TL;DR: the one-line reading.**

**One-line reading:** goinfer is a single-request-first engine that trades breadth for a static binary,
no native dependency, and a decode you can reproduce bit-for-bit. On GPU greedy decode of the three Qwens it is ahead of Ollama in every
graded cell on both machines but one: CUDA in 10 of its 11 graded cells from 128 to 8000 tokens (1.04–1.94×), LEVEL on the 7B at
8000 (0.98×; re-anchored 2026-11-19/20 at driver 595.112.07, the 1.5B and 7B re-measured at the int8-head default the same day, the 0.5B at 8000 VOID), and Metal in all 12 from 128 to 3900
(1.05–1.40×, 2026-10-04); on the 0.5B and 1.5B at v0.27.0 against a newer Ollama, 1.03–1.26× and LEVEL on the 0.5B at 3900 (1.01×, 2026-12-15, §B15). Its time to first token on the 1.5B is ahead of or level with Ollama on both GPUs at every graded
length (CUDA 4.69× / 1.44× at K = 512 / 3900, both AMBIGUOUS-HIGH on Ollama's own spread, 2026-11-20). It is
behind mlx-lm on Apple Silicon decode (0.67–0.76× on mlx-lm's single-request path, like for like, §B11; 0.88× on the 1.5B at 3900, §B15) and on long-prompt time to first token (0.92× at 3900 tokens, §B15), behind llama.cpp on CPU decode at depth 128 (0.85–0.96× on x86, 2026-12-19, and 0.37–0.79× on the M1 Pro, 2026-12-03), though ahead of it at 3,900 on x86 on the 0.5B and 1.5B (1.16× / 1.04×), behind Ollama on
x86 CPU decode in every graded cell (0.82–0.96× on the 0.5B, 1.5B, 7B, phi3-mini and gpt-oss 20B, greedy, Ryzen 9 5900XT at a 3.3 GHz ceiling, 2026-12-19, §B14) and on the first token there on the 1.5B and phi3-mini (0.79–0.86×) and gpt-oss 20B (0.53×), ahead on the 0.5B's at 3,900 (1.07×), behind both peers on phi3-mini on CUDA (0.91× / 0.79× Ollama at 128 / 3900) and on Metal (0.89× / 0.86× Ollama at 128 / 3900, and 0.70× on the first token at 512; 2026-12-18, §B13), and behind llama.cpp `a37cc46` on the CUDA 7B from 3900 tokens (0.97× / 0.91×) and the 1.5B at 8000 (0.95×). Where it loses it loses
honestly, and the losses are in this table rather than below it. *(Until 2026-11-20 this paragraph quoted the 2026-09-29 sweep and §B11's CUDA rows.)* *(Until 2026-10-05 this paragraph quoted the 2026-09-25
sweep: 10 of 12 CUDA cells level or ahead, and behind on Apple Silicon at depth.)*

**From the TL;DR: the lane paragraph's GPU sentences.**

> The GPU backends are the exception: the cgo-free CUDA backend is **ahead of
> Ollama on dense 4-bit greedy decode in 10 of its 11 graded cells** of the 2026-11-19/20 pre-registered re-anchor (0.5B / 1.5B / 7B,
> 128 to 8000 tokens, 1.04–1.94× at the int8-head default for 1B+; LEVEL on the 7B at 8000, the 0.5B at 8000 VOID), with time to first token 4.69× at K = 512 and
> 1.44× at 3900 on the 1.5B (both capped by Ollama's own spread: AMBIGUOUS-HIGH)
> ([`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md)); Metal is ahead of Ollama in all
> 12 of its decode cells (2026-10-04) and behind mlx-lm. On CUDA llama.cpp is still ahead on the 0.5B at 2048 and 3900
> tokens, and level with goinfer at 8000. *(Until 2026-10-05 this sentence quoted the 2026-09-25 sweep: 10 of 12 cells
> level or ahead, two void, with llama.cpp ahead at 8000 on every model.)* *(This sentence said "a real edge only on small-model
> decode at short context (0.5B 1.24×, 1.5B 1.13×) … losing long-context decode" until 2026-09-25; that was §B8's
> 2026-08-26 reading, before flash-decode.)* *An earlier draft of this paragraph said `0.5B ~1.7×` and `parity
> at 1.5B`, from the 476-vs-268 pairing whose goinfer half was retired as a methodology mismatch —
> both figures are withdrawn; §B8 measured 332.7 vs 268.7 server-to-server.*

---

## The TL;DR's remaining re-anchor, x86 CPU, prefill and ASR chronology, moved 2026-12-27

Moved verbatim when `benchmarks.md`'s TL;DR peer rows switched to `repotool benchmarks-tldr` reading stored grader outputs (`docs/benchmarks-tldr.json`).

**From the TL;DR: the re-anchor history paragraph.**

**Re-anchored, with two stated exceptions.** Every row the 2026-08-25 re-anchor scoped — the
peer comparisons in §B2/§B4/§B5/§B6/§B7 — has been re-measured on the current stack (RTX 2070
SUPER, driver `595.91.07`, Nobara 44 / kernel 7.2.0, CUDA 13.2) against **Ollama v0.32.5**, or
deliberately withdrawn. **The nobara CUDA and x86 CPU peer rows were re-anchored again on 2026-11-19/20, after the driver moved to `595.112.07` (kernel 7.3.0)** ([`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md)). Mac CPU decode was last measured 2026-08-24 until the 2026-09-17 dense
re-run below updated it (§ "Re-run 2026-09-17 — MacBook"); Mac Metal decode picked up two new
cells (0.5B, phi3-mini) the same night and re-confirmed the existing 1.5B/7B anchor unchanged; the phi3-mini one is superseded (2026-12-18, §B13).
**Peer prefill has a harness since 2026-09-01** (now `go run ./cmd/repotool bench-peer-prefill`): the CUDA and Metal time-to-first-token
rows in the table come from it. *(Until 2026-10-05 this sentence said peer prefill had no harness.)* **Not covered, and it
says so in place:** the Mellum2 MoE prefill row is a Linux row from June the re-anchor never scoped; it is marked stale
and sits in `legacy-benchmarks.md` §A. The SigLIP vision-prefill row was the same kind of stale
row but **is current again as of 2026-09-08** (§A, "Vision tower CPU prefill") — re-measured,
not re-anchored against a peer (no vision peer harness exists either).

**From the TL;DR: the x86 CPU row's pre-2026-12-19 history and sources.**

| | verdict | source |
|---|---|---|
| **x86 CPU decode and time to first token** (earlier readings) | *Earlier, with the memory at 3,600 MT/s and older peers, so not comparable with the row above:* **Measured 2026-12-03 on the new CPU (pre-registered, two passes, goinfer `2fe047e5d`, llama.cpp `a37cc46`, Ollama 0.32.5, GPU hidden; CPU boost off, a 3.3 GHz ceiling; goinfer 32 threads, the peers 16). Decode at depth 128, against Ollama / llama.cpp: 0.5B 0.89× / 0.72×, 1.5B 0.82× / 0.74×, 7B 0.92× / 0.90×, phi3-mini 0.73× / 0.70×, gpt-oss 20B 0.90× / 0.86×, all BEHIND. At 3,900: 0.5B 0.74× / 0.64×, 1.5B 0.69× / 0.63×. Time to first token, goinfer's speed ÷ Ollama's at 128 / 512 / 3,900: 0.5B 1.29× (AHEAD) / 0.73× / 0.27×, 1.5B 0.78× / 0.68× / 0.43×, 7B 0.63× / 0.64× / not run, phi3-mini 0.22× (AMBIGUOUS) / 0.23× / 0.27×; against llama.cpp every row is 0.17–0.62× (phi3-mini at 128 AMBIGUOUS on spread, the rest BEHIND).** *Earlier, on the Ryzen 7 3700X (16 threads) this machine had until 2026-11-30:* **Re-measured 2026-11-22 at the v0.25.0 release binary (pre-registered, cells e and v, depth 128, Ollama CPU-forced): the 0.5B LEVEL 1.02× (58.3 vs 56.9 tok/s; it was BEHIND 0.87× at `e29da447`), against llama.cpp `a37cc46` 0.90× (BEHIND); phi3-mini BEHIND 0.83× (8.9 vs 10.7); gpt-oss 20B BEHIND 0.96× (9.8 vs 10.2 tok/s, both corrected for the three harmony header tokens neither engine streams; the ratio is the same uncorrected). Re-anchored 2026-11-19/20 (cells e, v; depth 128, Ollama CPU-forced, the same weights both sides for the vetted two): at the int8-head default (re-measured 2026-11-20, `48d15271c`) the 1.5B **BEHIND 0.93×** (22.2 vs 23.9 tok/s) and the 7B **LEVEL 0.99×** (5.9 vs 6.0), against llama.cpp 0.81× / 0.93× (with `--embed-int4=true`: 1.5B LEVEL 1.01×, 7B AHEAD 1.04×); phi3-mini BEHIND 0.763 (8.2 vs 10.7); gpt-oss 20B BEHIND 0.923 (9.9 vs 10.7, goinfer at its default, now `int4`; was 0.696 at `int4mix`), both superseded by 2026-11-22's readings above. Against llama.cpp `a37cc46`: 0.77× / 0.89× / 0.98× (BEHIND / BEHIND / LEVEL; the 0.5B's 0.77× is superseded by 2026-11-22's 0.90×).** *Earlier:* **Of the three Qwen anchors, goinfer is behind on the 0.5B only** — pre-registered, re-run 2026-09-29 (cell e, depth 128): 0.5B **BEHIND 0.91×** (52.0 vs 57.4 tok/s; 09-25: 0.80×), 1.5B **LEVEL 1.01×** (24.3 vs 24.0), 7B **AHEAD 1.04×** (6.2 vs 6.0), the last two valid for the first time (09-25 voided both on early stops). llama.cpp is still ahead: goinfer 0.81× / 0.91× / 0.98×. **Two vetted checkpoints are behind** (pre-registered, 2026-10-07, depth 128, same weights both sides, Ollama CPU-forced): phi3-mini at `--quant q4k` **BEHIND 0.763** (8.2 vs 10.8 tok/s; it supersedes the different-weights phi3-mini CPU cell in §B5.1's greedy backends table) and gpt-oss 20B at int4mix **BEHIND 0.696** (7.5 vs 10.7) | [`measurements/ks10-x86-peers-2026-12-03/README.md`](measurements/ks10-x86-peers-2026-12-03/README.md); earlier: [`measurements/peer-cpu-v0.25.0-2026-11-22/README.md`](measurements/peer-cpu-v0.25.0-2026-11-22/README.md) (the 0.5B); [`measurements/peer-reanchor-2026-11-19/README.md`](measurements/peer-reanchor-2026-11-19/README.md) cells e, v; earlier: [`measurements/peer-sweep-2026-09-29.md`](measurements/peer-sweep-2026-09-29.md) cell e; §B8 backend table; [`measurements/peer-vetted-2026-10-07-nobara-pc.md`](measurements/peer-vetted-2026-10-07-nobara-pc.md) cells 1a, 1b |
| **Prefill** (November comparison note) | The 4.69× at 512 tokens that this row carried from November was against Ollama 0.32.5; it does not hold against current releases, and v0.27.0 at int4 already read 0.77× there, with no graded claim (2026-12-13, §B16) | §B16 |
| **Speech recognition, served** (initial 2026-12-17/18 reading) | **First measured 2026-12-17/18 (pre-registered, goinfer `1e7eb2e20`, 73 LibriSpeech clips, greedy, goinfer's speed ÷ the peer's): BEHIND in all six graded cells.** | [`measurements/is-asrm-2026-12/RESULTS.md`](measurements/is-asrm-2026-12/RESULTS.md), [`measurements/is-b6-audio-peers-2026-12/RESULTS.md`](measurements/is-b6-audio-peers-2026-12/RESULTS.md); §B12 |
