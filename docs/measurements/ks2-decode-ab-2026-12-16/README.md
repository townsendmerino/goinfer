# KS2: the decode K·Q product's share of a token at depth 3,900 on the Ryzen (2026-12-16)

## Registration (written before any cell)

**Question.** On current main, what share of a decode token at depth 3,900 is the K·Q product (the attention scores, which read
K), on Qwen2.5-Coder 0.5B and 1.5B, on a Ryzen 9 5900XT? PT13 read 7.4% and 9.7% by profile on a 4-core i5. The share bounds what
key-tiled K (KS2 D, parked) could ever buy: D's 2026-12-01 estimates, 1.153× (0.5B) and 1.159× (1.5B), need 13.3% and 13.7% of the
token removed.

**Instrument.** An in-process A/B, one model a process, `GOINFER_TEST_MEMLIMIT=off` (the decoder test binary otherwise caps
`GOMEMLIMIT` and forces `FreeOSMemory` every 3 s). `TestKS2_kqShareAB` and a test-only switch, both local and not committed
(`local-test-only.patch` here):

- **A**: the build as it is: the do-nothing arm.
- **B**: the same process with the decode K·Q product skipped (the K = 1 calls of `MatmulQKAcc64*`; the score buffer keeps what it last
  held, so the softmax and the P·V product do the same work on stale scores). B removes the product's time and its reads of K: an
  upper bound on what any K layout could save.
- Served options: CPU, `int4`, KV `auto` (f16 on this CPU), the v19 sidecar, the default head; greedy; a 3,900-token prompt (the
  KS0 text), 24 tokens out; every generation prefills afresh with the switch off (it acts on decode rows only).
- **Order:** pairs alternate A B, B A, … : six pairs a model, after one warm-up. **Metric:** decode wall per token, (last token −
  first token) ÷ (tokens − 1). Per pair, S = 1 − B ÷ A.

**Reading rule, per model.**

- **D's estimate cannot hold on this box** if every pair's S is below that model's need (13.3% on the 0.5B, 13.7% on the 1.5B):
  even a free K·Q product would not reach it, and the ceiling is 1 ÷ (1 − S).
- **Not excluded** if the median S is at or above the need.
- **Ambiguous, parked** otherwise.

The median S, its range and the A-to-A spread across the run (the do-nothing arm against itself) are reported with it.

**Stopping rule.** Six pairs a model, fixed; no early stop.

**Validity.** A cell starts at a 1-minute load of 8.0 or less (the test waits for it); one that starts with less than 4 GB available is
void and re-run in its place. CPU boost is left as found and recorded. Exclusive timing lock.

**Budget.** 13 generations a model, each with a 3,900-token prefill: about 6 min for the 0.5B and 13 min for the 1.5B with boost on.

## Result (21:22–22:07 PST, read 22:10)

**Answer.** On current main on the Ryzen, the decode K·Q product is **8.4% of a token at depth 3,900 on the 0.5B and 6.5% on the
1.5B** (medians of six pairs). Every pair is under D's need, on both models. **By the rule, D's estimate cannot hold on this box:**
even a K·Q product that took no time would give at most 1.118× (0.5B) and 1.077× (1.5B), taking each model's largest pair, against the
1.153× and 1.159× it was parked on.

| model | A, ms a token | B (K·Q off), ms a token | S = 1 − B ÷ A, six pairs | median S | need for D | A-to-A spread |
|---|---|---|---|---:|---:|---:|
| 0.5B | 18.92–19.58 | 17.41–17.64 | 10.5, 8.5, 7.9, 9.4, 8.4, 7.9% | **8.4%** | 13.3% | 3.4% |
| 1.5B | 48.71–49.22 | 45.67–45.91 | 6.9, 7.1, 5.9, 6.1, 6.8, 6.2% | **6.5%** | 13.7% | 1.1% |

- B is faster in every pair (12 of 12). The A-to-A spread (largest minus smallest of the six A readings, over their median) is under
  half of the smallest S on either model.
- PT13's profile on a 4-core i5 read 7.4% (0.5B) and 9.7% (1.5B). Here the order is reversed: the 0.5B's share is the larger one.
  This record does not say why.
- B removes the product's time and its reads of K, so S is an upper bound on what any K layout, key-tiled or other, could save at this
  depth.

## Validity

- Every generation started at a 1-minute load of 7.97 or less (the test waits for 8.0; its own 3,900-token prefills raise the load)
  with at least 58.6 GB available. No void cell; no generation stopped early (24 tokens in all 26).
- KV f16 (`auto`), int4 layout canonical, from the v19 sidecars, as serve resolves them (the banner line is in each log).
- CPU boost **on** throughout, governor `powersave`, EPP `balance_performance`, power profile `balanced`. With boost on, the 3,900-token
  prefill took 25 s (0.5B) and 90 s (1.5B) at the default 32 workers (the clock collapse `docs/measurements/ks9-ffn-ipc-2026-12-16`
  reads). Decode at depth is not that path, and A and B prefill identically (the switch acts on decode rows only).
- AMD Ryzen 9 5900XT, 64 GB at 2,133 MT/s (the memory profile is off since 2026-12-12; KS2 D's 2026-12-01 estimate ran at 3,600). goinfer `origin/main` `1a29efdd6`, aikit v2.2.4, Go 1.27.2, `GOMAXPROCS` 32, `GOINFER_TEST_MEMLIMIT=off`, one model a process,
  exclusive timing lock. A desktop session was logged in; the photo server's containers were running.

## Files

`local-test-only.patch` (the switch in `internal/runtime/cpuengine` and `decoder/ks2_kq_ab_test.go`, which also holds KS5 (b)'s local
test; not committed as code), `run-chain.sh` (this and the KS5 re-read, one process a model), `ks2-0.5B.log`, `ks2-1.5B.log`,
`chain.log`.
