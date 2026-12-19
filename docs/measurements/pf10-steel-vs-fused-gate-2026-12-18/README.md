# Metal prefill attention at head dim 96, the fast kernel against today's (PF10): gate registered 2026-12-18

**Status: REGISTERED, before either kernel has run on these prompts.**

**Question.** On Phi-3-mini (`q4k`), is `attention_prefill_steel_hd96` no further from the CPU f32 reference than `attention_prefill_fused`, today's kernel, within a small
allowance? The [first gate](../pf10-steel-hd96-gate-2026-12-18/README.md) asked whether either matches the one-token path, and read ambiguous. The maintainer chose this test on 2026-12-18.

**Design.** 20 new documents (set C: `prompts/`, picked by the rule in `pick-prompts.py`, none in set A or B), each at 256, 512, 1,024 and 3,900 tokens: 80 prompts, 64 teacher-forced
positions each, both kernels on one load, order alternating. References: CPU f32, exact attention, built as before. The one-token path is not run. Two conditions, **each graded alone; both must pass**:
- **short:** 256, 512 and 1,024, 3,840 positions. The document is the unit (its three depths are nested), so n = 20.
- **deep:** 3,900, 1,280 positions, n = 20.

**Criteria, per condition** (`fidelity.NonInferior`, one-sided 95% bounds over documents, fast against today's):
- (a) hard flips: fast ≤ today's + 2√today's;
- (b) top-1 agreement: lower bound of the difference ≥ −1.0 point;
- (c) mean KL: upper bound of the ratio ≤ 1.10.

**Why these margins.** They are the ones that admitted this model's `q4k` batched pass ([record](../op6mp-2026-11/README.md), 2026-11-20) and the int8 pass
([record](../kv-precision-2026-10/p3b-2.md)), fixed before either PF10 reading. **Already seen when they were adopted here:** at 256 to 1,024, fast over today's KL 0.994 (upper bound 1.002), agreement
equal, no hard flips; at 3,900, fast over the one-token path 1.042 (upper bound 1.078), today's kernel not run. So a pass was likely on the short condition before this was written; the deep one is the open question.
Allowances add up: the batched pass was itself admitted within 1.10 of the one-token path (read 0.999, upper bound 1.006).

**Power at n = 20** (first gate's per-document spread resampled; at 3,900 the fast-against-one-token spread stands in, since today's was not run there):

| true KL ratio | 1.00 | 1.05 | 1.06 | 1.08 | 1.10 | 1.12 | 1.15 |
|--|--|--|--|--|--|--|--|
| short: chance (c) holds | 100% | 100% | 100% | 100% | 4% | 0% | 0% |
| deep: chance (c) holds | 100% | 100% | 95% | 36% | 10% | 2% | 0% |

So a pass rules out a KL loss of about 12% or more at 3,900, and says nothing finer than that. At the margin itself the deep bound is looser than its nominal 5%, because a few documents carry most of the KL.
(b) at 3,900: a true loss of 0.5 point passes 76% of the time, 1 point 10%, 1.5 points 0.1%. Ten documents would pass a true 1.10 at 3,900 17% of the time; thirty would cut that only to 7%, for half as much reference time again.

**Outcomes.**
- **PASS:** (a), (b) and (c) hold in both conditions. The fast kernel becomes the default at head dim 96, and nowhere else.
- **AMBIGUOUS:** not a pass, but in both conditions (a) holds, (b)'s bound is ≥ −2.0 points and (c)'s is ≤ 1.25 (the band of the [gpt-oss gate](../ks-o4-2026-10/README.md)).
- **FAIL:** anything else. After AMBIGUOUS or FAIL the kernel stays off and the choice returns to the maintainer. No re-run with another bar.

**Void, the whole run:** a missing reference or one whose prompt hash differs; a layer that ran another kernel; today's kernel not repeating itself bit for bit; an interrupted run. A void run is listed and re-run
whole. No document is dropped or replaced. **Stopping rule:** fixed N, one run, no score printed before the last prompt.

**Run.** Apple M1 Pro, 16 GB, by day, checkpoint on the internal SSD, context 4,096, exclusive timing lock, fit check first, no bypass; about 30 minutes. Not timed, so load does not void it. Harness:
`TestSteelVsFusedGate` on the candidate branch; its patch is filed with the result. `TestKernelGate_selfCheck` ran first on made-up logits, 20 simulated gates a case: an equal and a better kernel always pass;
one 18% worse at only one depth range is always AMBIGUOUS; one 50% worse, 4 points less agreement at 3,900, or one extra hard flip always FAILS.
References: an amd64 Linux box, 62 GB, `run-refs.sh`, about 3 hours.

**After a pass, read only, no bar:** served time to first token at 512 and 3,900 (A B B A), decode after a long prompt, peak memory.

## Addendum, 2026-12-18 18:00 PST, before any reading: the run moves to the night, for memory

- **What happened.** The run started by day at 17:20 PST and the fit guard refused the load before either kernel ran: the GGUF load needs 6.42 GiB, so about 9.2 GiB available, and 8.21 GiB was
  (`attempt1-fit-refused.log`). Available memory stayed under 8.2 GiB until 17:57. No score exists from it.
- **The change.** The maintainer moved the run to the night queue, from 22:00 PST. The gate scores outputs, not time, so the hour does not bear on it. Kernels, prompts, references, criteria, bands and the one-run rule are unchanged,
  and so are the guard and its threshold. `run-gate-night.sh` retries a refusal made before the model is loaded, and never starts the gate again after one has loaded.
- **References.** `run-refs.sh` built the three short depths; `run-deep-queued.sh` built 3,900 with the same binary, prompts and settings, waiting in the timing lock's queue instead of polling. Its first start (15:49 PST) failed for
  lack of `go` on the path and wrote nothing; the 16:33 start built all 20, done 17:19. All 80 carry one source hash (`367264ec…`), and the copies match `p3m-setc-refs.sha256`.
