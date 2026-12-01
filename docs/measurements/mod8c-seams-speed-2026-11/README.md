# MOD8 group C: CPU decode speed with the per-token seams moved to fields (2026-11-30)

Tier 1 timed check for goinfer#1487. The question, the arms, the instrument, the statistic and the bar were registered in the
PR body before any cell ran.

- **Question:** does moving the nine per-token test seams off package globals (to `Model.seams`, `Cache.Seams`,
  `Engine.Seams` and `cpuengine.FloatActBackend`) change CPU decode speed?
- **Arms:** base `8924da61f` (origin/main at the branch point), head `99f228eaa`. Both are `cmd/serve` binaries built
  `-trimpath` with Go 1.27.2.
- **Instrument:** `scripts/bench_peer.py` through `run-speed.sh`.
  - Two goinfer arms, `-backend cpu`, qwen2.5-coder-0.5b-instruct q4_k_m. It loads its int4 CPU `.giw` sidecar, both from
    `~/models` on NVMe.
  - The calibrated 128-token prompt, greedy, 64 tokens × 8 completions × 2 runs per cell. Decode tok/s is timed client-side
    from the first streamed token.
  - The server is restarted every cell. `BENCH_ABBA=5` gives five mirrored quads, 10 A/B pairs, under the exclusive timing
    lock and the harness's Linux load gate (1-minute load average ≤ 1.0 at each cell's start).
- **Machine:** amd64, 16 cores, 62 GB RAM; the desktop compositor was the only other GPU client (the run used no GPU).
- **Statistic and bar:** per pair, head cell rate / base cell rate; a cell rate is the mean of its two runs. The median of the
  10 ratios at or above 0.99 ships; below 0.99 reverts the seams on the path.
- **Void rule:** a cell started with a 1-minute load average over 8.0, or with free memory under the fit need plus 2 GB, is
  void. The harness applies it at each cell's start and lists each void start.

## Result

| pair (block) | order | base tok/s | head tok/s | head/base | load1 at start (base, head) | available GB (base, head) | void starts |
|---|---|---|---|---|---|---|---|
| 1 | head first | 60.43 | 59.84 | 0.9903 | 0.79, 0.71 | 59.5, 59.5 | 0 |
| 2 | base first | 60.59 | 60.54 | 0.9991 | 0.74, 0.74 | 59.5, 59.5 | 0 |
| 3 | head first | 59.82 | 59.83 | 1.0003 | 1.0, 0.9 | 59.5, 59.5 | 0 |
| 4 | base first | 60.24 | 60.39 | 1.0025 | 0.79, 0.77 | 59.5, 59.5 | 0 |
| 5 | head first | 60.39 | 60.22 | 0.9971 | 1.0, 0.84 | 59.5, 59.5 | 0 |
| 6 | base first | 60.41 | 60.47 | 1.0010 | 0.87, 0.9 | 59.5, 59.5 | 0 |
| 7 | head first | 60.26 | 60.29 | 1.0005 | 0.99, 0.85 | 59.5, 59.5 | 0 |
| 8 | base first | 60.37 | 60.54 | 1.0029 | 0.76, 0.77 | 59.5, 59.5 | 0 |
| 9 | head first | 60.46 | 60.31 | 0.9975 | 0.94, 0.73 | 59.5, 59.5 | 0 |
| 10 | base first | 60.20 | 60.04 | 0.9974 | 1.0, 1.0 | 59.5, 59.5 | 0 |

**Verdict: ships.** The median ratio is 0.9997 against the 0.99 bar. Half the pairs are at or above 1. The lowest pair (0.9903)
is the run's first cell, which went to head. No cell started under heavy load: every start's 1-minute load average was at most 1.0 (the gate; the highest was 0.9995) and
59.5 GB was available. No void starts.

**Output identity** (`identity.py`, `identity.log`): one greedy 64-token completion with logprobs from each binary on the same
model. The sha256 over the content and the logprobs is the same for both arms.

**Fit check:** both binaries started with `-backend cpu`. Banner: weights 0.33 GiB, a 0.75 GiB KV ceiling at the 32768-token
cap, budget 41.6 GiB.

## Cells not counted

Two launches ran under a misconfigured plan and were stopped after their first cell, before any grading. Their cells are
not in `results.json`, and these are all the numbers they produced:

- `BENCH_CONFIGS=greedy` with `BENCH_SAMPLED_BACKEND=cpu` also planned a phase C greedy group, and
  `BENCH_DEPTH_BACKEND=cpu` without `BENCH_DEPTHS=none` planned phase B. That made 40 cells, not the registered 20.
- One head cell from each launch: 60.70 / 59.98 and 60.58 / 60.35 tok/s per run.

The counted run is `run-speed.sh` as committed, which plans exactly 20 phase A cells.
