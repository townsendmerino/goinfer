# Linux TE1 validation of `BENCH_IDLE_GATE=instant` (2026-12-14)

**Question.** Does `BENCH_IDLE_GATE=instant` (3 s `/proc/stat` CPU-busy sample ≤ 10% plus active-workload check, `cmd/repotool/bench_peer_http.go:bpInstantIdleSample`) match the `load` gate's A/A noise floor on Linux, hold during an all-core CPU hog, and release within 10 s after the hog stops?

## Machine and pins

- **Hardware:** NVIDIA GeForce RTX 2070 SUPER (8 GB), driver `620.70.06`, AMD Ryzen 9 5900XT (16 cores / 32 threads), 64 GB DDR4, Linux kernel 7.3.4.
- **Serve binary:** goinfer `v0.27.0` (`3e61316ee`, `serve-cuda-v0.27.0`), used for both `goinfer` and `goinfer_old` arms (same-binary A/A).
- **Harness:** `repotool` (`50e68f1d8`), run under the exclusive timing lock.
- **Checkpoint:** `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` on local NVMe, CUDA-resident (`int4`), depth 128, greedy, seed 1, `-ctx 4096`.

## Results

### 1. A/A noise equivalence (`BENCH_ABBA=2`, 4 blocks / 12 paired runs per gate)

| Gate | Cells (pairs) | RMS `ln(A/A)` | Pair ratio range | Max run-to-run spread | Gate wait / cell | Raw file |
|---|---:|---:|---|---:|---:|---|
| `BENCH_IDLE_GATE=load` | 8 (12) | 0.188% (`0.00188`) | `0.9971 – 1.0026` | 0.272% | 0.0 s | [`aa-load.json`](aa-load.json) |
| `BENCH_IDLE_GATE=instant` | 8 (12) | 0.074% (`0.00074`) | `0.9985 – 1.0011` | 0.185% | 3.0 s | [`aa-instant.json`](aa-instant.json) |

RMS ratio (`instant / load`): **0.39** (passes the TE1 noise bar; macOS TE1 passed at 1.04).

### 2. All-core CPU-hog block and release

- A 32-thread busy loop saturated CPU utilization at 100.0%. `BENCH_IDLE_GATE=instant` held continuously at `busy 100.0% (cap 10%)` for the entire duration of the hog without starting the cell ([`hog-gate-v2.log`](hog-gate-v2.log)).
- When the hog stopped (`1797286935.62`), the straddling 3 s window read `busy 31.0%` (+1.4 s) and the next window passed `preflight OK` at `1797286942.00` — **6.4 s** after the hog stopped (TE1 bar: ≤ 10 s).
- The admitted cell measured `265.6 tok/s` (`busy_pct: 0.3%`, `server_swap_peak_mib: 0`, [`hog-gate-v2.json`](hog-gate-v2.json)), matching the quiet baseline.

## Outcome

**PASS.** `BENCH_IDLE_GATE=instant` is validated on Linux on both TE1 criteria (A/A spread and CPU-hog block/release) and is the default idle gate for `repotool bench-peer-suite` on Linux as well as macOS.
