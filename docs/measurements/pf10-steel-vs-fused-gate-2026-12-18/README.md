# Metal prefill attention at head dim 96, the fast kernel against today's (PF10): gate registered 2026-12-18

**Status: PASS by the registered rule, 2026-12-18. The fast kernel becomes the default at head dim 96, decided by the maintainer the same day with the weak evidence at 3,900 tokens known.** The long-prompt half of this
gate was read on nonsense output: this model file's replies break down past about 2,250 tokens, with or without the change (§ "Found after the gate"). Long prompts are to be rechecked once the sliding window is fixed.
Everything down to the addendum is the registration.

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

## Addendum, 2026-12-18: two refused starts, before any reading

- **What happened.** Starts at 17:20 and 18:21 PST were refused by the fit guard before either kernel ran: the GGUF load needs 6.42 GiB, so about 9.2 GiB available, and 8.21 and 7.81 GiB were
  (`attempt1-fit-refused.log`, `attempt2-fit-refused.log`). Neither is a reading.
- **The change.** The run went to the night queue, first for 22:00 and then, at the maintainer's word, from 18:20. The gate scores outputs, not time, so the hour does not bear on it. Kernels, prompts, references, criteria, bands and the
  one-run rule are unchanged, and so are the guard and its threshold. `run-gate-night.sh` retries a refusal made before the model is loaded, and never starts the gate again after one has loaded.
- **References.** `run-refs.sh` built the three short depths; `run-deep-queued.sh` built 3,900 with the same binary, prompts and settings, waiting in the timing lock's queue instead of polling. Its first start (15:49 PST) failed for
  lack of `go` on the path and wrote nothing; the 16:33 start built all 20, done 17:19. All 80 carry one source hash (`367264ec…`), and the copies match `p3m-setc-refs.sha256`.

## Result, 2026-12-18 18:37 to 18:59 PST

One run, 22 minutes, no void (`gate.log`, per position `positions.jsonl.gz`). Built from `439ab885d`; nothing in the Metal backend differs on the main it was later merged with (`c5ea06b04`).

| | short (3,840 positions) | deep (1,280 positions) | bar |
|--|--|--|--|
| (a) hard flips, fast / today's | 0 / 0 | 0 / 0 | fast ≤ today's + 2√today's |
| (b) agreement, fast / today's | 99.66 / 99.66% | 98.98 / 99.38% | |
| (b) difference, lower bound | +0.000, −0.062 points | −0.391, −0.646 points | ≥ −1.0 |
| (c) mean KL, fast / today's | 0.00005610 / 0.00005739 | 0.00020841 / 0.00020597 | |
| (c) ratio, upper bound | 0.978, 1.012 | 1.012, 1.055 | ≤ 1.10 |
| **verdict** | **pass** | **pass** | |

**The load differs from the first gate's, which the registration did not say.** This gate loaded the `.gguf` directly, which keeps its Q5_K attention weights as stored and is the default load since 2026-12-18. The first gate loaded the
`q4k` sidecar, where those weights are int8, so its KL was about ten times higher. On the sidecar the two kernels have been compared at 256 to 1,024 tokens only (fast over today's KL 0.994).

## Served, before and after

Two server builds that differ only in this change (`c5ea06b04` and the branch merged with it), A B B A, a fresh server a cell, three prompts a size, greedy, 64 tokens, context 4,096 (`served-abba.py`, `served-abba.log`, `served-cells.json`).
Apple M1 Pro, 16 GB, 19:31 to 19:37 PST, exclusive timing lock, load 1.4 to 1.9 at each start, no void cell. Medians of six:

| | before | after | |
|--|--|--|--|
| first token, about 512 tokens | 1.70 s | 1.46 s | 1.16x, lower in 6 of 6 pairs |
| first token, about 3,890 tokens | 24.12 s | 12.85 s | 1.88x, lower in 6 of 6 pairs |
| decode after 512 | 35.6 tok/s | 36.1 tok/s | no clear difference |
| decode after 3,890 | 27.6 tok/s | 27.6 tok/s | the same |
| peak memory, the two cells | 7,424 and 7,243 MB | 7,400 and 7,302 MB | no clear difference |

- The six replies are the same text on both builds.
- The load is the sidecar (`--quant q4k`), not the default direct one, which the fit guard refused at 19:28. The prompt kernel is the same on both. The direct load is not timed.
- A first start at 19:28 stopped during calibration, before any timed cell: a prompt ran past the context. The script was corrected and restarted.

## Found after the gate: this file's replies break down past about 2,250 tokens, before and after the change

Reading the served replies showed nonsense after every 3,890-token prompt, on both builds. One question over growing prompts on the unchanged build (`reply-by-depth.py`): sensible at 2,247 tokens and below, blank lines at 2,595,
nonsense at 3,244. With `--exact-prefill`, which reads the prompt one token at a time and runs neither fast kernel, it breaks at the same 2,595. Output: `reply-by-depth.log`.

- **Another engine does the same with this file.** llama.cpp 0.3.0 (build 10621, `c1d0e7a00`), asked four of the same questions: sensible at 864 and 2,247 tokens, 48 newlines at 2,595, gibberish at 3,244
  (`lcpp-depth.py`, outcome noted in `lcpp-depth-result.txt`). So the breakdown comes with the model file, not from goinfer's kernels.
- **Likely cause, not yet tested by a fix.** Phi-3-mini-4k was trained with a 2,047-token sliding window. The safetensors configuration declares it and goinfer applies it; this GGUF conversion dropped the key, so goinfer runs full
  attention (`decoder/metal_coverage_flags_test.go` pins that difference). Past the window the model sees distances it never trained on.
- **What it does to this gate.** The CPU references load the same file and run full attention too, so the deep condition compared the kernels on output that is already broken (mean entropy 3.2 nats against about 1.6 at the short
  depths). It does show the fast kernel follows the reference arithmetic at that length about as well as today's. It does not show that sensible replies at 3,900 tokens are unharmed. The short condition is unaffected.
- **What it does to the speed figure.** The time to first token at 3,890 tokens is real, but no one gets a usable reply from this file there. With a window applied, the prompt pass does different work and would need timing again.

## Files

`harness.patch` (the gate test, prompt set C and the reference test's Phi-3 cell; applies to `c5ea06b04`, and is not in the tree), `run-refs.sh`, `run-deep-queued.sh`, `run-gate.sh`, `run-gate-night.sh`, `p3m-setc-refs.sha256`
(the references stay out of the repository), and the logs named above.
