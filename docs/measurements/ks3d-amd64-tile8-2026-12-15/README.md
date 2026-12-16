# KS3d: the 8-row amd64 W4A8 prompt tile and the 8-row panel rule (2026-12-15)

Evidence for aikit PR townsendmerino/aikit#147 (branch `ks3d-tile8`, head `be68a3f`; the driver code is unchanged since `384f438`, and later commits touch only the changelog and the test-only harness). On amd64 AVX2 cores without AVX-512 VNNI, the canonical int4 prompt-tile driver `w4a8TileRowsPanel` now runs eight activation rows per weight-row unpack (`dotW4A8Tile8RowW16AVX2`), then one 4-row tile when M%8 >= 4. Its activation panel is the old row count rounded up to a multiple of 8. Outputs are bit-identical at every M. The maintainer's decision (2026-12-15, relayed by the coordinator) was to ship the tile together with the panel rule, (T), with the PR held for an i5-8257U re-timing at its default width before merge. That re-timing is in (below): at the i5's default 8 workers the new driver is slower in no cell (cell medians 1.011-1.045).

**Read for the shipped code:** amendment 4's confirmation of aikit `384f438`, the code in the PR. Every cell is faster than the replaced driver: Qwen2.5 1.5B gate 1.056-1.117 and down 1.075-1.242, at M 32/512 and 1/8/16 workers, with 9/10 or 10/10 pairs faster in every cell. **Read for the decision:** run 3 (the benchmark-only arm), which adds the 7B's down at 1.199-1.287.

## Provenance

- **System:** AMD Ryzen 9 5900XT (Zen 3, 16 cores / 32 threads, 512 KB L2 per core, 2 x 32 MB L3), 64 GB DDR4 at 2,133 MT/s (the box's memory setting since 2026-12-12), Linux 7.3.4, `amd-pstate-epp` with `powersave` / `balance_performance`, Go 1.27.5.
- **Code:** aikit `ks3d-tile8`. Runs 1-3 at `5a51f6f` (kernels and the benchmark-only driver) plus the harness, whose final form is `6480e9e`. Confirmation 3 at `6b69f75` (the first merged driver). Confirmation 4 and the identity logs at `384f438` (the restructured driver; `e34e09b` adds only the changelog).
- **Matrices:** layer 14 of `qwen2.5-coder-1.5b-instruct-q4_k_m.int4.cuda.v19.giw` (gate K 1536 N 8960, down K 8960 N 1536) and of `qwen2.5-7b-instruct-q4_k_m.int4.cuda.v19.giw` (gate K 3584 N 18944, down K 18944 N 3584). Both files are in `~/models` on local NVMe. The matrices are canonical int4 with group 32, dumped by a throwaway in-package extractor (not committed). The `cpu-amd64` .giw holds the same canonical layout, so `w4a8TileRowsPanel` is the production path (the amd64 row4 layout is opt-in only). They are not byte-for-byte the i5 run's matrices.
- **Instrument:** `TestW4A8Tile8ABBA` (aikit, test-only, in-process). Each pair runs base P T T P base: time-symmetric for both ratios, so a linear drift cancels.
  - Arms: base = the replaced 4-row driver (`w4a8TileRowsPanelRef` from `384f438`; the then-production driver before it); P = that driver on the new panel; T = the 8-row driver (the benchmark-only `w4a8TileRowsPanel8` in runs 1-3, production `w4a8TileRowsPanel` in confirmations 3-4).
  - Before each pair: one idle second, in which other processes' CPU time is read from /proc/stat minus this process; then, from run 3 on, one discarded base arm.
  - Each arm runs about 250 ms of calls. Every call is timed from run 2 on, and the per-arm median is the primary statistic.
  - Ratio = base time / new time, so above 1 means the new arm is faster.
  - Column fan-out is `parallelSpawnCols`, as in the KS3 arms, not production's `ws.parallel` pool.
- **Conditions:** the exclusive timing lock was held for every timed run, and the photo server was paused for each one. Times: run 1 15:37:52-15:43:13, run 2 15:44:19-15:46:18, run 3 15:47:10-15:56:33, confirmation 3 16:43-16:46, confirmation 4 17:08-17:13 PST.
  - Void rule (registered): a pair is void when other processes used more than 1.0 CPU in its idle second. No pair was void: two pairs read 0.78 and 0.89 CPU, and every other pair read under 0.33.
  - Tctl was 43-80 C. The 1-minute load average is in the CSVs but counts the run's own workers, so it is context only.

## Registration and amendments

The rule was written before run 1: the shipping rule's four conditions per change (bit-identical; scratch and allocated memory not higher; faster on >= 9 of 10 pairs per cell; replaces code rather than adding a path), else the 1.05x bar. Each amendment was saved before the run it governs (file times recorded).

1. **Amendment 1, after run 1:** at 16 workers, single arms ran 2-5x their usual time, in all arms. So the four 16-worker cells were re-run with every call timed (run 2), keeping mean and median.
2. **Amendment 2, after run 2:** two findings, and run 3, with a discarded warm-up arm after the idle second, became the read.
   - The stalls are single calls of 12-17x the median call.
   - Gate at M 32 is an A/A control for P: the old 84-row panel already exceeds M, so P runs the base code. It read 1.003 / 1.014 / 1.039 at 1 / 8 / 16 workers, because base ran cold first after the idle second. That position bias inflates every ratio of runs 1-2; with the warm-up arm the control reads 0.999 / 0.997 / 1.000.
3. **Amendment 3, after the build:** confirm the merged driver `6b69f75`, 5 pairs, 12 1.5B cells.
   - Rule: every T above 1.00, and no cell more than 0.03 below run 3.
   - **FAIL:** all 12 above 1.00, but four cells dropped more than 0.03. At 1 worker T read a consistent 0.008-0.014 lower while P read as in run 3: the merge had put a per-row ragged-group check and a variable-length row loop into the 8-row path.
4. **Amendment 4, after restructuring the driver (`384f438`):** the full-K path is the measured arm's loop, and the ragged K and the 4-row tail sit outside it. Confirmation at 10 pairs.
   - Rule: every T above 1.00, and each 1-worker cell within 0.015 of run 3.
   - **PASS:** gate M 32 1.056 (run 3: 1.048), gate M 512 1.058 (1.056), down M 32 1.093 (1.093), down M 512 1.075 (1.076).

## Bit-identity (all PASS; logs `ryzen/identity-384f438-*.log`)

- The kernel against two 4-row calls (group counts 1-301, padded stride, a per-row perturbation check).
- The production driver plus the one-row tail against the replaced driver plus the same tail, at every M from 1 to 48, on K 32 / 101 / 1536 / 4881 / 8960 (ragged included), at 1, 3 and 16 workers and three panel sizes.
- The LayoutRow4 driver against its replaced copy over the same M range.
- The real 1.5B and 7B gate and down projections at M 32 / 36 / 509 / 512 with 1, 8 and 16 workers.
- Each comparison checks every output bit for bit, with a zero-scale activation row. Three planted bugs turned the tests red: a mop-up off by one, a row4 tail reading the wrong rows, and a 4-row tail writing 3 rows.
- Also passing: M-consistency (`TestMatmulBTW4A8_MConsistent` and the row4 and split-half dispatch variants), `TestKernelRegistry_complete` and `TestOverRead_everyKernel`. The VNNI tile's test skips on this host, which has no AVX-512 VNNI.

## Memory (`ryzen/memory-*.log`; 1 worker, one call over all N columns)

Allocations are unchanged: 0 per direct driver call against 0 for the replaced driver (`TestW4A8TileRowsPanel_allocsNotAboveRef`), and 1 / 192 B per harness call in every arm. The unpacked weight row scratch is unchanged too: 2K bytes, 3 KB at K 1536 up to 37 KB at K 18944. The activation panel is a window of the existing activation buffer, not an allocation, but its cache footprint grows:

| matrix | M | panel rows old -> new | panel bytes old -> new | weight-row unpack passes at M 512, old -> new |
|---|---|---|---|---|
| 1.5B gate K 1536 | 512 | 84 -> 88 | 129,024 -> 135,168 (+4.8%) | 7 -> 6 |
| 1.5B down K 8960 | 32, 512 | 12 -> 16 | 107,520 -> 143,360 (+33%) | 43 -> 32 |
| 7B gate K 3584 | 512 | 36 -> 40 | 129,024 -> 143,360 (+11%) | 15 -> 13 |
| 7B down K 18944 | 32, 512 | 4 -> 8 | 75,776 -> 151,552 (+100%) | 128 -> 64 |

At M 32 the gate panels (32 rows) are unchanged. Two SMT siblings' worst-case panels plus their unpacked weight rows come to 2 x 148 KB + 2 x 37 KB, about 370 KB: inside Zen 3's 512 KB L2, but over the i5-8257U's 256 KB.

## The 16-worker stalls (seen in all arms, not diagnosed)

At 16 workers, the box's default width, a single call occasionally takes 12-17x the median call: about 150 ms against 11 ms at gate M 512. It shows in 0 to 10 of a 16-worker cell's 10 pairs (a pair counts when its slowest call is over 3x its arm's median). It hits base, P and T alike, while other processes are idle. At 1 and 8 workers no call reached 2.8x the median. Per-call medians are immune to it and per-arm means are not, which is why the 16-worker mean ratios swing (0.30-2.70 in run 1). The harness fans out with goroutines spawned per call, not production's persistent pool, and whether production prefill at 16 workers pays the same stall is not measured.

## Confirmation 4: the shipped code (`384f438`), 10 pairs, per-call medians

Source: ryzen/confirm4-384f438-20261215-1708.csv; ratio from per-arm median call time.

| cell | void | P median | P faster | T median | T faster | T/P median | Tctl C | pairs with a stall |
|---|---|---|---|---|---|---|---|---|
| 1.5B gate K1536 N8960, M 32, 1 w | 0 | 1.001 | 5/10 | 1.056 | 10/10 | 1.053 | 44-72 | 0 |
| 1.5B gate K1536 N8960, M 32, 8 w | 0 | 0.999 | 2/10 | 1.069 | 10/10 | 1.070 | 70-76 | 0 |
| 1.5B gate K1536 N8960, M 32, 16 w | 0 | 0.997 | 5/10 | 1.067 | 9/10 | 1.071 | 64-76 | 10 |
| 1.5B gate K1536 N8960, M 512, 1 w | 0 | 1.001 | 8/10 | 1.058 | 10/10 | 1.056 | 75-76 | 0 |
| 1.5B gate K1536 N8960, M 512, 8 w | 0 | 0.997 | 5/10 | 1.117 | 10/10 | 1.112 | 75-78 | 0 |
| 1.5B gate K1536 N8960, M 512, 16 w | 0 | 0.994 | 4/10 | 1.094 | 9/10 | 1.096 | 64-78 | 6 |
| 1.5B down K8960 N1536, M 32, 1 w | 0 | 1.053 | 10/10 | 1.093 | 10/10 | 1.039 | 64-77 | 0 |
| 1.5B down K8960 N1536, M 32, 8 w | 0 | 1.068 | 10/10 | 1.152 | 10/10 | 1.079 | 75-76 | 0 |
| 1.5B down K8960 N1536, M 32, 16 w | 0 | 1.045 | 7/10 | 1.083 | 9/10 | 1.037 | 61-77 | 10 |
| 1.5B down K8960 N1536, M 512, 1 w | 0 | 1.036 | 10/10 | 1.075 | 10/10 | 1.039 | 76-77 | 0 |
| 1.5B down K8960 N1536, M 512, 8 w | 0 | 1.051 | 10/10 | 1.205 | 10/10 | 1.135 | 76-78 | 0 |
| 1.5B down K8960 N1536, M 512, 16 w | 0 | 1.053 | 9/10 | 1.242 | 10/10 | 1.132 | 59-77 | 4 |

P, every pair:

| cell | pairs 1-n |
|---|---|
| 1.5B gate, M 32, 1 w | 0.996 1.002 0.998 0.999 1.003 0.996 1.002 1.004 1.003 0.998 |
| 1.5B gate, M 32, 8 w | 1.002 0.999 0.993 0.952 0.999 0.999 0.999 0.998 1.001 1.000 |
| 1.5B gate, M 32, 16 w | 1.050 0.981 0.856 0.935 1.074 1.041 1.000 0.965 0.995 1.000 |
| 1.5B gate, M 512, 1 w | 1.000 1.000 1.000 1.002 1.002 0.999 1.002 1.002 1.000 1.010 |
| 1.5B gate, M 512, 8 w | 1.083 0.976 1.187 1.018 0.969 0.957 1.056 0.954 1.020 0.906 |
| 1.5B gate, M 512, 16 w | 1.029 0.935 0.914 1.069 1.005 0.946 0.992 0.997 0.931 1.035 |
| 1.5B down, M 32, 1 w | 1.052 1.053 1.052 1.054 1.054 1.052 1.054 1.053 1.053 1.053 |
| 1.5B down, M 32, 8 w | 1.025 1.065 1.069 1.068 1.065 1.068 1.071 1.073 1.065 1.069 |
| 1.5B down, M 32, 16 w | 1.073 1.013 1.036 0.959 1.054 1.127 1.119 0.982 1.064 0.950 |
| 1.5B down, M 512, 1 w | 1.036 1.037 1.034 1.038 1.035 1.036 1.029 1.035 1.036 1.036 |
| 1.5B down, M 512, 8 w | 1.046 1.181 1.034 1.045 1.059 1.049 1.031 1.087 1.052 1.104 |
| 1.5B down, M 512, 16 w | 1.069 7.349 1.033 1.012 1.063 1.062 1.020 0.990 1.085 1.044 |

T, every pair:

| cell | pairs 1-n |
|---|---|
| 1.5B gate, M 32, 1 w | 1.049 1.057 1.048 1.056 1.056 1.050 1.057 1.057 1.057 1.051 |
| 1.5B gate, M 32, 8 w | 1.060 1.067 1.062 1.071 1.065 1.069 1.073 1.070 1.073 1.068 |
| 1.5B gate, M 32, 16 w | 1.090 1.015 1.027 1.056 1.120 1.135 1.076 1.073 1.061 0.985 |
| 1.5B gate, M 512, 1 w | 1.052 1.058 1.061 1.058 1.057 1.058 1.058 1.058 1.057 1.068 |
| 1.5B gate, M 512, 8 w | 1.093 1.154 1.298 1.127 1.032 1.069 1.183 1.113 1.121 1.093 |
| 1.5B gate, M 512, 16 w | 1.113 0.986 1.174 1.156 1.096 1.045 1.093 1.166 1.092 1.069 |
| 1.5B down, M 32, 1 w | 1.093 1.093 1.093 1.093 1.093 1.091 1.095 1.093 1.095 1.093 |
| 1.5B down, M 32, 8 w | 1.153 1.155 1.156 1.153 1.137 1.157 1.149 1.152 1.150 1.142 |
| 1.5B down, M 32, 16 w | 1.128 1.088 1.073 0.991 1.079 1.171 1.150 1.007 1.110 1.024 |
| 1.5B down, M 512, 1 w | 1.075 1.078 1.075 1.079 1.076 1.074 1.074 1.077 1.076 1.075 |
| 1.5B down, M 512, 8 w | 1.202 1.323 1.216 1.226 1.140 1.208 1.232 1.179 1.161 1.153 |
| 1.5B down, M 512, 16 w | 1.110 8.284 1.268 1.151 1.280 1.341 1.083 1.096 1.216 1.291 |

## Run 3: the read for the decision (benchmark-only 8-row arm), 10 pairs, per-call medians

Source: ryzen/run3-1.5b-20261215-1547.csv; ratio from per-arm median call time.

| cell | void | P median | P faster | T median | T faster | T/P median | Tctl C | pairs with a stall |
|---|---|---|---|---|---|---|---|---|
| 1.5B gate K1536 N8960, M 32, 1 w | 0 | 0.999 | 3/10 | 1.048 | 10/10 | 1.048 | 46-76 | 0 |
| 1.5B gate K1536 N8960, M 32, 8 w | 0 | 0.997 | 2/10 | 1.042 | 10/10 | 1.051 | 74-80 | 0 |
| 1.5B gate K1536 N8960, M 32, 16 w | 0 | 1.000 | 5/10 | 1.046 | 8/10 | 1.051 | 64-79 | 7 |
| 1.5B gate K1536 N8960, M 512, 1 w | 0 | 1.002 | 10/10 | 1.056 | 10/10 | 1.054 | 76-77 | 0 |
| 1.5B gate K1536 N8960, M 512, 8 w | 0 | 0.990 | 4/10 | 1.116 | 8/10 | 1.098 | 76-80 | 0 |
| 1.5B gate K1536 N8960, M 512, 16 w | 0 | 1.004 | 8/10 | 1.058 | 8/10 | 1.054 | 65-80 | 6 |
| 1.5B down K8960 N1536, M 32, 1 w | 0 | 1.051 | 10/10 | 1.093 | 10/10 | 1.040 | 68-78 | 0 |
| 1.5B down K8960 N1536, M 32, 8 w | 0 | 1.043 | 10/10 | 1.118 | 10/10 | 1.070 | 77-78 | 0 |
| 1.5B down K8960 N1536, M 32, 16 w | 0 | 1.083 | 10/10 | 1.171 | 10/10 | 1.061 | 64-78 | 9 |
| 1.5B down K8960 N1536, M 512, 1 w | 0 | 1.036 | 10/10 | 1.076 | 10/10 | 1.039 | 76-79 | 0 |
| 1.5B down K8960 N1536, M 512, 8 w | 0 | 1.060 | 8/10 | 1.125 | 10/10 | 1.098 | 77-80 | 0 |
| 1.5B down K8960 N1536, M 512, 16 w | 0 | 1.050 | 9/10 | 1.197 | 10/10 | 1.139 | 65-80 | 3 |

P, every pair:

| cell | pairs 1-n |
|---|---|
| 1.5B gate, M 32, 1 w | 0.998 1.000 0.999 0.998 1.001 0.998 0.997 0.998 1.001 1.000 |
| 1.5B gate, M 32, 8 w | 1.001 0.920 0.993 0.997 0.998 0.992 0.984 0.999 1.076 0.998 |
| 1.5B gate, M 32, 16 w | 1.015 1.093 0.955 0.963 1.013 0.922 0.987 1.030 0.979 1.117 |
| 1.5B gate, M 512, 1 w | 1.001 1.002 1.000 1.003 1.001 1.001 1.003 1.000 1.006 1.002 |
| 1.5B gate, M 512, 8 w | 0.975 0.997 1.037 0.984 0.948 0.928 1.028 0.912 1.035 1.058 |
| 1.5B gate, M 512, 16 w | 1.009 1.004 1.035 1.003 1.001 1.068 1.004 1.075 0.993 0.964 |
| 1.5B down, M 32, 1 w | 1.051 1.051 1.051 1.051 1.050 1.051 1.048 1.051 1.050 1.051 |
| 1.5B down, M 32, 8 w | 1.045 1.040 1.042 1.046 1.044 1.048 1.036 1.046 1.042 1.035 |
| 1.5B down, M 32, 16 w | 1.095 1.072 1.058 1.060 1.231 1.067 1.129 1.094 1.098 1.013 |
| 1.5B down, M 512, 1 w | 1.035 1.036 1.036 1.030 1.036 1.036 1.041 1.041 1.035 1.035 |
| 1.5B down, M 512, 8 w | 1.035 1.004 0.976 1.069 1.051 1.094 0.943 1.069 1.128 1.076 |
| 1.5B down, M 512, 16 w | 1.015 7.479 1.052 1.057 1.063 1.025 1.047 1.060 0.988 1.048 |

T, every pair:

| cell | pairs 1-n |
|---|---|
| 1.5B gate, M 32, 1 w | 1.048 1.048 1.049 1.042 1.046 1.048 1.048 1.041 1.049 1.048 |
| 1.5B gate, M 32, 8 w | 1.069 1.058 1.003 1.052 1.063 1.049 1.030 1.003 1.035 1.006 |
| 1.5B gate, M 32, 16 w | 1.122 1.144 0.982 0.929 1.239 1.032 1.046 1.047 1.034 1.116 |
| 1.5B gate, M 512, 1 w | 1.056 1.058 1.056 1.057 1.056 1.051 1.056 1.053 1.061 1.039 |
| 1.5B gate, M 512, 8 w | 1.076 1.132 1.110 0.965 0.941 1.131 1.122 1.079 1.200 1.133 |
| 1.5B gate, M 512, 16 w | 0.955 1.014 0.998 1.114 1.026 1.021 1.091 1.164 1.116 1.120 |
| 1.5B down, M 32, 1 w | 1.092 1.093 1.093 1.093 1.093 1.093 1.091 1.092 1.092 1.093 |
| 1.5B down, M 32, 8 w | 1.116 1.108 1.110 1.109 1.106 1.123 1.122 1.124 1.119 1.121 |
| 1.5B down, M 32, 16 w | 1.261 1.077 1.122 1.223 1.207 1.158 1.183 1.185 1.095 1.075 |
| 1.5B down, M 512, 1 w | 1.075 1.076 1.075 1.076 1.075 1.077 1.084 1.079 1.075 1.076 |
| 1.5B down, M 512, 8 w | 1.081 1.068 1.121 1.199 1.192 1.183 1.078 1.192 1.076 1.130 |
| 1.5B down, M 512, 16 w | 1.168 8.157 1.253 1.254 1.169 1.198 1.158 1.196 1.197 1.137 |

Source: ryzen/run3-7b-20261215-1547.csv; ratio from per-arm median call time.

| cell | void | P median | P faster | T median | T faster | T/P median | Tctl C | pairs with a stall |
|---|---|---|---|---|---|---|---|---|
| 7B down K18944 N3584, M 32, 1 w | 0 | 1.203 | 10/10 | 1.236 | 10/10 | 1.028 | 72-78 | 0 |
| 7B down K18944 N3584, M 32, 8 w | 0 | 1.190 | 10/10 | 1.258 | 10/10 | 1.059 | 75-77 | 0 |
| 7B down K18944 N3584, M 32, 16 w | 0 | 1.175 | 10/10 | 1.283 | 10/10 | 1.088 | 64-77 | 0 |
| 7B down K18944 N3584, M 512, 1 w | 0 | 1.203 | 10/10 | 1.241 | 10/10 | 1.030 | 78-79 | 0 |
| 7B down K18944 N3584, M 512, 8 w | 0 | 1.148 | 10/10 | 1.199 | 10/10 | 1.032 | 76-78 | 0 |
| 7B down K18944 N3584, M 512, 16 w | 0 | 1.171 | 10/10 | 1.287 | 9/10 | 1.089 | 60-76 | 8 |

P, every pair:

| cell | pairs 1-n |
|---|---|
| 7B down, M 32, 1 w | 1.202 1.203 1.204 1.204 1.200 1.205 1.199 1.202 1.201 1.228 |
| 7B down, M 32, 8 w | 1.191 1.198 1.207 1.183 1.200 1.183 1.189 1.217 1.185 1.187 |
| 7B down, M 32, 16 w | 1.112 1.148 1.221 1.167 1.233 1.211 1.183 1.127 1.202 1.154 |
| 7B down, M 512, 1 w | 1.206 1.204 1.206 1.203 1.203 1.203 1.205 1.202 1.203 1.208 |
| 7B down, M 512, 8 w | 1.126 1.241 1.095 1.143 1.197 1.153 1.159 1.135 1.276 1.139 |
| 7B down, M 512, 16 w | 1.203 1.162 1.136 1.200 1.169 1.124 1.174 7.963 1.155 1.184 |

T, every pair:

| cell | pairs 1-n |
|---|---|
| 7B down, M 32, 1 w | 1.236 1.236 1.237 1.237 1.236 1.238 1.233 1.236 1.235 1.263 |
| 7B down, M 32, 8 w | 1.259 1.264 1.284 1.248 1.273 1.255 1.258 1.290 1.255 1.256 |
| 7B down, M 32, 16 w | 1.199 1.228 1.284 1.280 1.354 1.306 1.230 1.281 1.365 1.316 |
| 7B down, M 512, 1 w | 1.242 1.240 1.242 1.241 1.244 1.237 1.241 1.239 1.240 1.245 |
| 7B down, M 512, 8 w | 1.159 1.284 1.194 1.135 1.204 1.197 1.234 1.201 1.269 1.160 |
| 7B down, M 512, 16 w | 1.297 1.256 1.294 1.325 1.286 1.250 1.287 8.545 0.985 1.268 |

## Evidence runs (kept, not the read)

Run 1 (as first registered, mean ratios, no warm-up arm), run 2 (16-worker re-run, per-call medians, no warm-up arm), and confirmation 3 (the first merged driver `6b69f75`, 5 pairs, the amendment-3 FAIL).

Source: ryzen/run1-20261215-1537.csv; ratio from per-arm mean call time.

| cell | void | P median | P faster | T median | T faster | T/P median | Tctl C | pairs with a stall |
|---|---|---|---|---|---|---|---|---|
| 1.5B gate K1536 N8960, M 32, 1 w | 0 | 1.003 | 10/10 | 1.051 | 10/10 | 1.047 | 46-74 | - |
| 1.5B gate K1536 N8960, M 32, 8 w | 0 | 1.014 | 8/10 | 1.058 | 9/10 | 1.049 | 74-78 | - |
| 1.5B gate K1536 N8960, M 32, 16 w | 0 | 1.048 | 6/10 | 1.135 | 10/10 | 1.133 | 64-78 | - |
| 1.5B gate K1536 N8960, M 512, 1 w | 0 | 1.004 | 9/10 | 1.057 | 10/10 | 1.054 | 75-76 | - |
| 1.5B gate K1536 N8960, M 512, 8 w | 0 | 0.993 | 4/10 | 1.066 | 10/10 | 1.060 | 76-79 | - |
| 1.5B gate K1536 N8960, M 512, 16 w | 0 | 0.974 | 4/10 | 1.095 | 9/10 | 1.136 | 63-79 | - |
| 1.5B down K8960 N1536, M 32, 1 w | 0 | 1.053 | 10/10 | 1.094 | 10/10 | 1.039 | 66-77 | - |
| 1.5B down K8960 N1536, M 32, 8 w | 0 | 1.064 | 10/10 | 1.177 | 10/10 | 1.083 | 75-78 | - |
| 1.5B down K8960 N1536, M 32, 16 w | 0 | 1.134 | 7/10 | 0.836 | 4/10 | 0.840 | 63-78 | - |
| 1.5B down K8960 N1536, M 512, 1 w | 0 | 1.036 | 10/10 | 1.077 | 10/10 | 1.040 | 76-77 | - |
| 1.5B down K8960 N1536, M 512, 8 w | 0 | 1.077 | 10/10 | 1.129 | 10/10 | 1.043 | 76-78 | - |
| 1.5B down K8960 N1536, M 512, 16 w | 0 | 1.041 | 7/10 | 1.170 | 9/10 | 1.084 | 64-78 | - |

Source: ryzen/run2-w16-20261215-1544.csv; ratio from per-arm median call time.

| cell | void | P median | P faster | T median | T faster | T/P median | Tctl C | pairs with a stall |
|---|---|---|---|---|---|---|---|---|
| 1.5B gate K1536 N8960, M 32, 16 w | 0 | 1.039 | 9/10 | 1.072 | 10/10 | 1.044 | 44-64 | 6 |
| 1.5B gate K1536 N8960, M 512, 16 w | 0 | 1.005 | 7/10 | 1.084 | 10/10 | 1.091 | 63-65 | 4 |
| 1.5B down K8960 N1536, M 32, 16 w | 0 | 1.126 | 10/10 | 1.228 | 10/10 | 1.094 | 64-65 | 9 |
| 1.5B down K8960 N1536, M 512, 16 w | 0 | 1.005 | 5/10 | 1.164 | 10/10 | 1.148 | 65-67 | 3 |

Source: ryzen/confirm3-6b69f75-20261215-1643.csv; ratio from per-arm median call time.

| cell | void | P median | P faster | T median | T faster | T/P median | Tctl C | pairs with a stall |
|---|---|---|---|---|---|---|---|---|
| 1.5B gate K1536 N8960, M 32, 1 w | 0 | 1.004 | 3/5 | 1.034 | 5/5 | 1.030 | 44-72 | 0 |
| 1.5B gate K1536 N8960, M 32, 8 w | 0 | 1.000 | 3/5 | 1.011 | 4/5 | 1.010 | 72-73 | 0 |
| 1.5B gate K1536 N8960, M 32, 16 w | 0 | 0.996 | 2/5 | 1.077 | 4/5 | 1.047 | 63-74 | 4 |
| 1.5B gate K1536 N8960, M 512, 1 w | 0 | 1.001 | 3/5 | 1.042 | 5/5 | 1.039 | 74-75 | 0 |
| 1.5B gate K1536 N8960, M 512, 8 w | 0 | 1.012 | 3/5 | 1.068 | 5/5 | 1.064 | 74-76 | 0 |
| 1.5B gate K1536 N8960, M 512, 16 w | 0 | 0.962 | 1/5 | 1.033 | 3/5 | 1.074 | 63-76 | 5 |
| 1.5B down K8960 N1536, M 32, 1 w | 0 | 1.051 | 5/5 | 1.079 | 5/5 | 1.026 | 64-76 | 0 |
| 1.5B down K8960 N1536, M 32, 8 w | 0 | 1.042 | 5/5 | 1.115 | 5/5 | 1.074 | 74-76 | 0 |
| 1.5B down K8960 N1536, M 32, 16 w | 0 | 1.009 | 3/5 | 1.091 | 3/5 | 1.038 | 62-74 | 3 |
| 1.5B down K8960 N1536, M 512, 1 w | 0 | 1.036 | 5/5 | 1.068 | 5/5 | 1.031 | 75-76 | 0 |
| 1.5B down K8960 N1536, M 512, 8 w | 0 | 0.999 | 2/5 | 1.036 | 4/5 | 1.076 | 75-77 | 0 |
| 1.5B down K8960 N1536, M 512, 16 w | 0 | 1.048 | 5/5 | 1.236 | 5/5 | 1.178 | 63-76 | 3 |

## The i5-8257U runs (4 cores / 8 threads, 256 KB L2 per core; default width 8 workers)

The same arms were run on an earlier commit with a different harness. Raw CSVs: `i5/step1-20261215-1118.csv` and `i5/step1b-20261215-1406.csv`, one row per arm with ns per call.
- That harness: A B B A over alternating arms, 10 pairs, ratio = baseline time / 8-row time, activations quantized outside the timer.
- Conditions: every pair started at <= 60 C, no void pair (maximum 1-minute load 2.2), on AC, exclusive lock.
- Its matrices came from its own extractor, also layer 14 of a 1.5B.
- It is a different machine and a different session, so these are not ratios against the Ryzen's.

**Step 1 (aikit `f28e7b3`, 11:18 PST): 8-row driver against today's tile4, panel rounded down to 8 rows (the confound).**

| matrix | M | workers | median ratio | pairs 8-row faster |
|---|---|---|---|---|
| gate K1536 N8960 | 32 | 1 | 1.070 | 10/10 |
| gate | 32 | 8 | 1.016 | 9/10 |
| gate | 512 | 1 | 1.082 | 10/10 |
| gate | 512 | 8 | 1.021 | 9/10 |
| down K8960 N1536 | 32 | 1 | 0.997 | 4/10 |
| down | 32 | 8 | 0.982 | 0/10 |
| down | 512 | 1 | 0.981 | 3/10 |
| down | 512 | 8 | 0.964 | 0/10 |

Down lost because rounding the panel down to 8 rows gave the 8-row driver 1.5x the weight-row unpacks at K 8960 (8-row against 12-row panels).

**Step 1b (aikit `5a51f6f`, 14:06-14:19 PST): panel rounded up to 8 (the rule shipped here); tile4m is the 4-row driver on the same panel (an equal unpack count).**

| matrix | M | workers | baseline | median ratio | pairs 8-row faster |
|---|---|---|---|---|---|
| gate | 32 | 1 | tile4 | 1.039 | 10/10 |
| gate | 32 | 8 | tile4 | 1.012 | 6/10 |
| gate | 512 | 1 | tile4 | 1.056 | 10/10 |
| gate | 512 | 8 | tile4 | 1.011 | 8/10 |
| down | 32 | 1 | tile4 | 1.107 | 10/10 |
| down | 32 | 8 | tile4 | 1.043 | 9/10 |
| down | 512 | 1 | tile4 | 1.075 | 10/10 |
| down | 512 | 8 | tile4 | 1.025 | 8/10 |
| down (control) | 32 | 1 | tile4m | 1.032 | 9/10 |
| down (control) | 32 | 8 | tile4m | 1.002 | 7/10 |
| down (control) | 512 | 1 | tile4m | 1.042 | 10/10 |
| down (control) | 512 | 8 | tile4m | 1.012 | 10/10 |

At the i5's default 8 workers nothing cleared 1.05x. The tile alone (against tile4m) was worth 3-4% at one worker and 0-1% at eight. The Ryzen's T/P column is the same comparison at 16 workers: 1.04-1.13 in confirmation 4. 
**Re-timing of the PR's code (aikit `e34e09b`, 18:05-18:14 PST): today's driver (tile4 = `w4a8TileRowsPanelRef`) against the PR's `w4a8TileRowsPanel` (tile8).** Raw CSV: `i5/retime-e34e09b-20261215-1805.csv`, with one row per arm and ns per call. This record recomputed every cell from it.
- Method: tile-only timing, a separate process per arm, A B B A, 10 pairs per cell, on real 1.5B layer-14 gate and down.
- Conditions: every pair started at package <= 60 C; a pair was void if other processes used more than 1.0 CPU in its quiet second (none was; the maximum was 0.58); exclusive lock, on AC.
- Why not `TestW4A8Tile8ABBA`: that harness reads temperature only from an AMD k10temp sensor and has no start-temperature gate. So the i5 used the benchmark's tile4 and tile8 arms with an outer per-pair temperature gate and the same void rule.
- Before timing, the identity tests and `TestW4A8TileRowsPanel_allocsNotAboveRef` passed at `e34e09b` on the i5. The test-only reference driver's body is identical to `w4a8TileRowsPanel` as it stood on aikit main before the PR.

| matrix | M | workers | median ratio (today / new) | pairs new faster |
|---|---|---|---|---|
| gate | 32 | 8 (default) | 1.014 | 9/10 |
| gate | 512 | 8 (default) | 1.011 | 8/10 |
| down | 32 | 8 (default) | 1.045 | 8/10 |
| down | 512 | 8 (default) | 1.036 | 10/10 |
| gate | 32 | 1 | 1.045 | 10/10 |
| gate | 512 | 1 | 1.059 | 10/10 |
| down | 32 | 1 | 1.100 | 10/10 |
| down | 512 | 1 | 1.076 | 10/10 |

At the default width no cell median is below 1.00. The single pairs below 1.00 at 8 workers were gate M 32 (0.967), gate M 512 (0.974, 0.995) and down M 32 (0.992, 0.951). The over-L2 panel shows no loss there: at K 8960 two SMT siblings hold about 322 KB of panel plus unpacked row against a 256 KB L2, and down is the matrix that gains most at 8 workers. The gain at the default width is small (gate about 1%, down about 4%); at one worker it is 4.5-10%.

## Not measured

- The opt-in LayoutRow4 driver took the same change and was checked for bit-identity only, never timed.
- No end-to-end TTFT was taken. These are kernel-level ratios on one layer's projections.
- Production's `ws.parallel` pool at 16 workers was not timed (see the stalls above).

## Files

- `summarize.py` regenerates every Ryzen table above from its CSV (`--pairs` for every pair).
- `ryzen/run3.sh` and `ryzen/confirm4.sh` are the run scripts.
- `ryzen/*.csv` hold one row per pair: per-arm mean and median call times, both ratios, Tctl, the load average, other processes' CPU, the void flag, and the slowest call over the median.
