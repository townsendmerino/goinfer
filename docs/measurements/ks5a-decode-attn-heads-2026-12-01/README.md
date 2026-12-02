# KS5(a): one decode attention worker per head on x86 (Ryzen 9 5900XT, 2026-12-01)

**The change.** On non-arm64, decode's per-head attention fan-out (`cpuengine.DecodeScratch.HeadWorkerPool`) takes one worker per
query head up to GOMAXPROCS (`DecodeAttnOneHeadPerWorker`, `decodeAttnWorkerCap`), instead of `MaxAttnWorkers` (6, the M1 Pro's
P-core count). Prefill keeps `MaxAttnWorkers` and its scratch budget; arm64 is unchanged. The grouped-kernel scratch, which only the
arm64 grouped kernels read, is no longer allocated where `AttnGroupedKernels` is off, so a decode stream's scratch is smaller: at
3,900 keys, 32 slots of scores are about 1.0 MB against 6 slots of scores and grouped scores at about 1.3 MB.

**Why.** The KS0 pricing on this box (`docs/measurements/ks0-2026-12-01/README.md`, "The attention fan-out cap") read the attention
core at depth 3,900 as 24–54% of a token, set by heads per worker: 1.21× on the 1.5B, 1.44× on the 0.5B and 1.13× on phi3-mini at one
head per worker. The registration, its gates and bands are in the private notes (`tasks/task-cpu-kernel-speed-2026-12.md`, § "KS5",
(a)(1)), written before any arm ran.

## Provenance

nobara-pc, AMD Ryzen 9 5900XT (16 cores / 32 threads), kernel 7.3.4-202.nobara.fc44, `amd-pstate-epp`, governor `powersave`, EPP
`balance_performance`; goinfer `26a414fc0` (branch `ks-lead-ks5a`), aikit v1.82.0; models from `~/models` on NVMe (qwen2.5-coder 0.5B and
1.5B q4_K_M at `int4`, phi3-mini-4k at `q4k`, qwen2.5-7b q4_K_M at `int4` for the bit-identity gate); CPU KV f32 (the served default);
GOMAXPROCS 32; greedy. Gates under the shared timing lock, the A/B under the exclusive lock, started at load under 1.0.

## Gates

1. `TestDecodeScratch_headWorkerPool_decodeCap` (tier 0): 14 heads get 14 slots on this box (6 on the old code), the override works, no
   grouped scratch with `AttnGroupedKernels` off. PASS (`tier0.log`).
2. `TestCPURoofline_decodeAttnHeads_logitsBitIdentical`: 48 greedy decode steps, every logit compared with `!=` between the default
   and `MaxAttnWorkers`: **0 differ** on the 0.5B (151,936 logits a step), the 1.5B (151,936) and the 7B (152,064) (`bitident.log`).
3. `go test -race ./internal/runtime/cpuengine/`: PASS (`race.log`).

## The A/B (`TestCPURoofline_decodeAttnHeadsAB`, 18:42–19:04 PST, `ab.log`)

Five interleaved pairs on one loaded model per cell; each generation 24 greedy tokens after a fresh prefill; "ON" is the new default.

| cell | pairs, ON is n× faster | median | registered bar |
|---|---|---:|---|
| 0.5B @128 | 1.044 1.004 1.017 1.005 1.059 | **1.017** | ≥ 0.99 |
| 0.5B @3,900 | 1.477 1.430 1.355 1.458 1.446 | **1.446** | ≥ 1.15 |
| 1.5B @128 | 1.009 0.881 1.024 1.015 1.017 | **1.015** | ≥ 0.99 |
| 1.5B @3,900 | 1.216 1.203 1.199 1.209 1.200 | **1.203** | ≥ 1.10 |
| phi3-mini @128 | 1.004 1.002 1.000 1.000 1.006 | **1.002** | ≥ 0.99 |

The 1.5B @128 pair at 0.881 is one ON generation at 30.5 ms against 26.5–26.6 in the other four. phi3-mini at 3,900 was not
re-run here (each generation re-prefills about 200 s); its price is KS0's window 4, 1.13× at one head per worker. Peak RSS of the whole
A/B process: 3.21 GB (both arms share it; phi3-mini dominates).

**Verdict: ships by the registered rule** (no cell's median under 0.99; the 3,900 cells at or above their bars).
