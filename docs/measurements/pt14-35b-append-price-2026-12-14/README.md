# PT14: where CUDA prefill time goes on Qwen3.6-35B-A3B appends (`r2` and `r3`, an RTX 2070 SUPER, 8 GB)

<!-- citations-at: d28ca43ff -->

> **Note, 2026-12-14 (later the same day):** superseded for the `PT14` decision by
> `docs/measurements/pt14-r3-direct-2026-12-14/README.md`. Two things below do not hold as read. The `r3` row was not
> measured: it is the difference of two single-run cold cells. And the headline shares are of `catSum`, which counts the
> MoE expert DMA twice, because the lapped profile serializes each expert copy that an unprofiled pass runs under the expert
> launches. The new record measures `r3` directly, with a profile that counts that DMA once. On wall time, attention is the
> largest part of `r3` (4.43 s against the MoE FFN's 3.31 s, of a 9.28 s wall). Read the same way, `r2` has the MoE FFN
> ahead by 0.16 s (13.23 s against 13.07 s). The text below is left as it was read.

**Status: read on 2026-12-14. A pricing run, not a gate: it prices the two append requests of the `PT17` long conversation
(`r2`: 8,192 tokens appended at 16,384 keys, written `8,192@16,384`; `r3`: 2,048 tokens appended at 24,576 keys, written
`2,048@24,576`) at `main` `d28ca43ff` (post-`v0.27.0`) to decide whether `hd = 256` fused attention is the largest remaining
part.**

**Answer.** Measured by stream-sync-bounded category sum (`catSum`, ~12% above pipelined wall):
- On **`r2` (`8,192@16,384`, `32.30 s` unprofiled wall)**, MoE FFN as a whole is **47.4%** (`17.19 s`), ahead of attention at
  **35.9%** (`13.01 s`), dense projections (`gemv`) at **15.0%** (`5.43 s`), and DeltaNet recurrence (`rec`) at **1.6%**
  (`0.57 s`). Broken into its five sub-parts, however, attention (`13.01 s`) is larger than any single MoE sub-part (expert
  upload/admit `6.82 s`, expert kernels `5.74 s`, shared expert `2.90 s`, route `1.41 s`, fold `0.17 s`).
- On **`r3` (`2,048@24,576`, `9.28 s` unprofiled wall)**, MoE FFN (**~42.8%**, `4.46 s`) and attention (**~42.5%**, `4.42 s`)
  are effectively tied in the derived delta (`cold 26,624` minus `cold 24,576`; see caveat below).
- Note on pipelining: because `catSum` inserts stream syncs that serialize async expert DMA with expert compute, the
  unprofiled pipelined wall hides part of `admit` under `expert`, which raises attention's share of actual wall time somewhat
  above its `catSum` share (`35.9%` on `r2`, `~42.5%` on `r3`).

## What was run

- **Machine:** an RTX 2070 SUPER (8 GB, driver `620.70.06`), an AMD Ryzen 9 5900XT (16 cores, 32 threads, boost on), 64 GB
  DDR4 configured at `2,133 MT/s` (firmware memory profile off per `PT2`), Linux kernel `7.3.4`, desktop compositor holding
  ~156 MiB VRAM, warm box under the exclusive timing lock (`repotool timing-lock run`), 2026-12-14.
- **Tree & versions:** clean worktree of `goinfer` at `d28ca43ff` with `go.work` from `go.work.example`; `aikit v2.2.1`
  (`go.mod`).
- **Model:** `/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw` on local NVMe. 40 layers, 256 experts of width
  512 with 8 routed a token, a shared expert of width 512, 16 query heads over 2 KV heads at head dim 256.
- **Instrument & prompt:** `backend/cuda/prefill_decomp_test.go:TestPrefillDecomp` with deterministic PRNG token IDs (greedy
  / seed: n/a, prefill-only). One unprofiled run and one profiled run per cell (`GOINFER_DECOMP_RUNS=1`):
  - `GOINFER_HEAVY_TESTS=1 GOINFER_DECOMP_RUNS=1 GOINFER_DECOMP_MOECACHE=1 GOINFER_DECOMP_MODEL=/home/francis/models/qwen3.6-35b-a3b-q4_k_m.int4.cuda.v19.giw GOINFER_DECOMP_K=24576 go test -tags "cuda goinfer_testhooks" -run TestPrefillDecomp -v -timeout 15m ./backend/cuda/ -decomp.ctx 32768 -decomp.append 8192`
  - Same command with `GOINFER_DECOMP_K=26624` and `-decomp.append 2048`.
- **Load plan:** `1,024`-row passes, `48` expert-cache slots a layer (`3.20 GiB` of `3.81 GiB` free VRAM; `62.8 MiB` KV8a
  checkpoint; `VmHWM` `37,061–37,180 MiB` of 64 GB host RAM, `VmSwap` `0.0 MiB`).

## Cells (seconds)

Categories: `gemv` (dense Q/K/V/O/DeltaNet projections), `attn` (folded split-KV attention), `rec` (Gated-DeltaNet
recurrence), `glue` (norms, RoPE, residual ops), `moeFFN` (routed + shared MoE FFN), `catSum` (sum of the five
stream-sync-bounded categories).

| cell | unprofiled wall | tok/s | gemv | attn | rec | glue | moeFFN | catSum | moeFFN% of catSum | attn% of catSum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cold `24,576` | 79.37 | 309.6 | 16.28 | 21.43 | 1.71 | 0.23 | 51.70 | 91.34 | 56.6% | 23.5% |
| `app 8,192@16,384` (`r2`) | 32.30 | 253.6 | 5.43 | 13.01 | 0.57 | 0.08 | 17.19 | 36.27 | **47.4%** | **35.9%** |
| cold `26,624` | 89.00 | 299.1 | 17.64 | 25.85 | 1.85 | 0.25 | 56.16 | 101.75 | 55.2% | 25.4% |
| `app 2,048@24,576` (`r3`) | 9.28 | 220.7 | 1.37* | 4.42* | 0.14* | 0.02* | 4.46* | 10.41* | ~42.8%* | ~42.5%* |

*\*Derived from unrounded values of `cold 26,624` minus `cold 24,576` (`17.641 - 16.276 = 1.365 s` gemv, `25.846 - 21.426 =
4.420 s` attn, `1.851 - 1.707 = 0.144 s` rec, `0.249 - 0.230 = 0.019 s` glue, `56.165 - 51.701 = 4.464 s` moeFFN,
`101.752 - 91.339 = 10.412 s` catSum; shares `13.1%` gemv, `42.5%` attn, `1.4%` rec, `0.2%` glue, `42.8%` moeFFN).
The `app 2,048@24,576` unprofiled wall (`9.279 s`, `220.7 tok/s`) was captured directly before the SSH connection dropped on
the local network (killing the foreground remote command; it was not detached to a remote log file). Because subtracting two
single-run `80–90 s` profiled cells carries run-to-run jitter (a 1% swing is ~`0.9 s`) and assumes comparable expert-cache
state entering the `24,576..26,623` tail passes, the `r3` category split is approximate rather than an exact direct read.
The ratio `catSum / wall` is `1.123×` on `r2` and `1.122×` on the derived `r3`, consistent with the other cells.*

### MoE FFN split (seconds)

| cell | route | admit (DMA) | expert kernels | fold | shared expert | sum of parts | moeFFN |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold `24,576` | 4.23 | 20.56 | 17.25 | 0.52 | 8.70 | 51.27 | 51.70 |
| `app 8,192@16,384` (`r2`) | 1.41 | 6.82 | 5.74 | 0.17 | 2.90 | 17.04 | 17.19 |
| cold `26,624` | 4.58 | 22.41 | 18.71 | 0.56 | 9.44 | 55.70 | 56.16 |
| delta (`26,624 - 24,576`, `r3` tail)* | 0.35 | 1.85 | 1.46 | 0.04 | 0.73 | 4.43 | 4.46 |

*The `0.15 s` gap on `r2` (`17.04 s` vs `17.19 s` `moeFFN`, and `0.43–0.47 s` on the cold cells) is unattributed host/loop
overhead inside `moeFFN` outside the five timed sub-laps. Unrounded shared-expert delta is `9.437 - 8.703 = 0.734 s`.*

### Ops and memory

- `app 8,192@16,384`: `517,738` launches (`1,720` folded split-KV groups, `0` `attn_fused`, `0` `gemm_mma`), `73,418 MiB`
  over `174,028` async uploads (`~10.5 GiB/s`, near the PCIe 3.0 x16 ceiling from page-locked host memory), `15,298` cache
  hits / `43,507` misses (`26.0%` hit rate at 48 slots), peak live scratch `368.91 MiB`, `VmSwap = 0.0 MiB`.
- `cold 26,624`: `1,681,213` launches (`3,720` folded split-KV groups), `241,024 MiB` over `571,316` async uploads, `49,681`
  hits / `142,829` misses (`25.8%` hit rate), peak live scratch `369.19 MiB`, `VmSwap = 0.0 MiB`.

## What this says about `PT14`

1. **Context against `PT17`'s served long conversation** (different harness, real text prompts, `docs/measurements/peer-refresh-v0.27.0-2026-12/README.md`):
   `TestPrefillDecomp` unprofiled walls (`32.30 s` on `r2`, `9.28 s` on `r3`) are within 3–6% of `PT17`'s served goinfer
   walls (`33.35 s` on `r2` against `llama.cpp` `27.80 s`; `9.90 s` on `r3` against `llama.cpp` `7.20 s`), confirming this
   decomposition is pricing the same regime.
2. **MoE FFN outweighs attention on `r2` (`47.4%` vs `35.9%` of `catSum`) and ties it on `r3` (`~42.8%` vs `~42.5%`).**
   When MoE FFN is split into sub-parts, attention (`13.01 s` on `r2`) is the largest single kernel group, ahead of expert
   uploads (`6.82 s`, PCIe-bound at `~10.5 GiB/s` with 48 slots) and expert kernels (`5.74 s`).
3. **Decision on `hd = 256` attention:** `PF3` (`#1686`) already shipped the bit-identical GQA-folded `hd = 256` attention
   (`splitkv_scores_fold` / `splitkv_vsum_fold`). A further speedup on `hd = 256` attention requires tensor cores (non-exact
   online softmax), which is not directly ruled out by `PF4` (which tested projection MMA rounding rather than attention),
   but does require a new registered fidelity gate on this recurrent family and maintainer sign-off. Given that MoE FFN is
   still equal or larger than attention through `26k` keys and bit-identical MoE/shared-expert levers carry no fidelity risk,
   `hd = 256` non-exact `attn_fused` remains unbuilt pending a maintainer decision.
