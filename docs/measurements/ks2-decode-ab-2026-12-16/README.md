# KS2: the decode K·Q product's share of a token at depth 3,900 on the Ryzen (2026-12-16)

## Registration (written before any cell)

**Question.** On current main, what share of a decode token at depth 3,900 is the K·Q product (the attention scores, which read
K), on Qwen2.5-Coder 0.5B and 1.5B, on a Ryzen 9 5900XT? PT13 read 7.4% and 9.7% by profile on a 4-core i5. The share bounds what
key-tiled K (KS2 D, parked) could ever buy: D's 2026-12-01 estimates, 1.153× (0.5B) and 1.159× (1.5B), need 13.3% and 13.7% of the
token removed.

**Instrument.** An in-process A/B, one model a process, `GOINFER_TEST_MEMLIMIT=off` (the decoder test binary otherwise caps
`GOMEMLIMIT` and forces `FreeOSMemory` every 3 s). `TestKS2_kqShareAB` and a test-only switch, both local and not committed
(`ks2-kq-off.patch` here):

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
