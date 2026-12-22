# Where gpt-oss 20B's first token goes on the Ryzen 9 5900XT (KS20, 2026-12-20)

**A diagnosis, not a ratio and not a published number.** Clock boost was on for these passes, and it was off for the
peer comparison this follows, so the times below are not comparable with that page. Read the shares.

**Answer.** The largest single part that is not matrix multiplication is the experts' activation function. It runs on one
core, one value at a time, while the other cores wait: **31% of the pass at the default 32 threads, 29% at 12.** At the
comparison's steady 3.3 GHz it is an estimated 2.2 s of the 6.80 s. The int4 matmuls are the largest part overall (58%)
and run within about a fifth of the dense model's rate. **Splitting the activation over the cores is the one lever to
try: an estimated 6.8 s to 4.8 s, about 60% of the gap to the peers' 3.63 and 3.64 s.**

**The lever was then built and timed, and it is not merged:** with clock boost on and the default 32 threads it makes the first token
about three times slower, because the clock collapses. At 12 threads it is 1.33 times faster. See "The fix, timed" below.

**Question.** At v0.27.0 a 512-token prompt took 6,800 ms to the first token, against 3,633 (Ollama) and 3,644 (llama.cpp)
([`peer-refresh-v0.27.0-2026-12`](../peer-refresh-v0.27.0-2026-12/README.md), clock boost off). Which part of the pass is it?

## Setup

goinfer `1a3ac36b1` (`origin/main`) plus scratch timers (`raw/scratch.patch`, not product code, arithmetic unchanged), Go 1.27.2. The
comparison's model file and flags: gpt-oss 20B `MXFP4` through its int4 `.giw` on local NVMe, `-backend cpu -ctx 4096 -quant int4`, f32 KV, GPU hidden,
its 512-token prompt with a new first word each time (517 tokens, one-token reply, nothing reused). Ryzen 9 5900XT, 16
cores / 32 threads, 62 GB, boost 1. 2026-12-20 07:46–08:00 PST, under the exclusive timing lock, photo server
paused. The server's own fit check passed, about 59 GB was available, 1-minute load at each cell's start was 1.4 to 4.0, the server never swapped, no cell
was void. Each cell is a fresh server and one unread warm-up; 32 and 12 threads ran in the order 32, 12, 12, 32. An
earlier start (`raw/run-1-cold.txt`) stopped after its first request: it read the weights from a cold disk, and the server's
memory-pressure guard refused the next request. The rerun read the file into memory first.

## The split

Median of six passes a width; time from the timers, which sum to the pass within 0.1%.

| part | 32 threads (default), ms | share | 12 threads, ms | share |
|---|---:|---:|---:|---:|
| experts: gate and up matmuls, with quantizing their input | 3,160 | 36.7% | 1,882 | 31.8% |
| **experts: activation (`gptOssExpertAct`), one core** | **2,636** | **30.6%** | **1,699** | **28.7%** |
| experts: down matmul, with quantizing its input | 1,006 | 11.7% | 952 | 16.1% |
| experts: gather, scatter, fold, one core | 300 | 3.5% | 220 | 3.7% |
| router matmul and routing | 27 | 0.3% | 25 | 0.4% |
| attention: q, k, v and o matmuls | 848 | 9.9% | 650 | 11.0% |
| attention: scores and softmax | 451 | 5.2% | 407 | 6.9% |
| norms, rope, residual, embedding, head | 80 | 0.9% | 73 | 1.2% |
| **the pass** | **8,604** | | **5,918** | |
| outside it: server and tokenizer, before the first token | 2 | | 2 | |
| outside it: after the first token, to the end of the reply | about 100 | | about 95 | |

(Rows with more than one timer add their medians, so a column can differ from the pass by 1%; the router row's matmul is from the logs.) No row
took the per-token fallback: all 24 layers ran the batched expert path in every pass.

**The profile agrees** (`raw/analysis.txt`, two traced passes at 32 threads and one at 12): the activation is 30.1%, 32.5% and 28.9% of the wall, on exactly one
running thread; all int4 matmuls 58.5%, 56.7% and 58.0%; quantizing activations about 1%. One thread runs alone for 35 to 37%
of the pass.

## The expert matmuls are not the main problem

- **Rate, 12 threads:** 1,235 GMAC in 2.83 s is **436 GMAC/s**, against **536** for Qwen2.5 7B's dense feed-forward (538 tokens, three passes, the
  same session, its activation included). At the dense rate the expert matmuls would save about 0.53 s, 9% of the pass.
- **Rows per expert:** 903 to 911 expert calls a pass. The median call has 5 or 6 rows and 55% have fewer than 8, but those hold only
  2.6% of the rows. Calls of 32 rows or more hold 91%. So the tiles do have enough rows, and short batches can be only a small part of the 9%.
- **Against the earlier records:** KS9 read about 94 GMAC/s at 32 threads on the 1.5B with boost on. That was before its kernels shipped, so it
  is not a reference for this build.

## Estimate at the comparison's clock

The activation alone, on one core: 50.6 cycles a value (`perf stat`, two runs), and a pass has 49,632 × 2,880 = 142.9 million
values. At 3.3 GHz that is **2.2 s, 32% of 6.80 s**. This is arithmetic from a cycle count, not a boost-off run.

| change | first token, estimated | peers ÷ goinfer |
|---|---:|---:|
| today | 6.80 s (measured) | 0.53 |
| **activation split over the cores** (0.15 to 0.18 s in a scratch loop, boost on) | **about 4.8 s** | **about 0.76** |
| activation free (ceiling) | 4.6 s | 0.79 |
| activation, gather, scatter and fold all free | about 4.3 s | 0.84 |

**The lever:** run `internal/runtime/cpuengine/forward_gptoss.go:gptOssExpertAct`'s rows through `internal/runtime/cpuengine/mlp.go:parallelRows`
in `GptOssMoEBatch`. Each row depends on itself alone, so the result stays bit-identical. The other MoE families' batched path
(`moeMLPBatchWith`) already splits its activation, with a vector kernel; gpt-oss's was never given either. It does not close the gap by itself: about
1.2 s would remain, and no other single part is that large apart from the matmuls.

**Decode:** the same function costs an estimated 4 ms of a 93 ms token (24 layers × 4 experts × 2,880 values). Splitting it
would not help there, since each call is too short. A vector version would help both.

## Two cautions

- **Grade the fix with boost off.** With boost on at 32 threads the clock falls to about 0.7 GHz under an unbroken all-core load
  ([`ks5b-width-shiprule-2026-12-17`](../ks5b-width-shiprule-2026-12-17/README.md)). The 7B shows it here: 78.7 s at 32 threads and 6.8 s at 12. gpt-oss
  averages 2.6 GHz, probably because its one-core stretches let the clock recover. Removing them could make it slower with boost on.
- Likewise gate and up take 3.1 times the down matmul at 32 threads for twice the work, and 2.0 times at 12. The falling clock would explain it; not checked.

## The fix, timed (2026-12-20 08:19–08:33 PST)

Branch `ks20-gptoss-act-rows` (40735bf08): `GptOssMoEBatch` passes the rows through `parallelRows`, up to 16 workers, and a call under 65,536 values
(23 rows) stays on one core. The merge rule and the runner were committed before the run (ce3fb9cfd, `raw/fix-pairs.py`): identical replies,
memory not higher, and at least 9 of 10 pairs faster at 32 threads with boost on. Base is e00e55cc0. Both servers stayed up,
each pair sent both a new 517-token prompt, in A B B A order, under the exclusive lock.

| threads | pairs | base, ms (median clock) | fix, ms (median clock) | base ÷ fix, median (range) | faster |
|---|---:|---:|---:|---:|---:|
| **32 (default)** | 10 | 8,120–12,091 (0.98–3.03 GHz) | 24,045–27,332 (0.67–0.81 GHz) | **0.341** (0.311–0.466) | **0 of 10** |
| 12 (reading only) | 5 | 5,885–5,959 (3.64–3.78 GHz) | 4,376–4,467 (3.72–3.89 GHz) | 1.335 (1.331–1.345) | 5 of 5 |

- **Rule: not met, not merged.** The branch is kept, with no pull request.
- **Outputs:** the reply and all 16 tokens' logprobs are identical in all 15 pairs. A test through `GptOssMoEBatch` holds the same bit for bit for
  expert calls of 1, 5, 70 and 76 rows, under `-race`, and goes red when a split range drops its last row.
- **Why it is slower:** the first caution above. The one-core stretches were what kept the clock up, and without them the fix's median clock was 0.67 to 0.81 GHz.
  One base pass fell too (0.98 GHz, 12.1 s).
- **What it does on a steady clock:** at 12 threads it saves about 1.5 s of 5.9 s, close to the whole activation (1.7 s).
- **Peak memory:** one prompt on a fresh server, 10,279 MiB against 10,239 (medians of three, ranges not overlapping), 40 MiB or 0.4% higher, so that arm
  of the rule is not met either. After eleven prompts it was lower: 10,863 against 10,957. The cause was not looked for. No swap.
- **Owed:** the same pairs with boost off, where the estimate above applies. Whether other machines' clocks fall this way is not known.

## Not checked

Boost off; what the roughly 100 ms after the first token is (about one decode step long); matmul time by batch size;
whether llama.cpp's or Ollama's passes split the same way.

## Files

`raw/`: `fix-pairs.py` and `fix-pairs.txt` (the fix's runner, rule and every pair), `run.txt` (every request, the split, the server's log line), `run.py` and `go.sh` (the runner), `scratch.patch` (the
timers and the cycle loop), `analysis.txt`, `cut.py`, `analyse.py` (PT13's attribution with gpt-oss's functions named), `activation.txt`, the CPU profiles and
the attribution per traced pass. The execution traces (1.5 to 3.4 MB) are not committed.
