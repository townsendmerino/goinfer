# PF8e: the x86 prefill attention worker cap, screened again after the unit hand-out

<!-- citations-at: 2be2205f9 -->

**Status: closed on 2026-12-09. The screen ran and decides nothing: no cap meets the pick rule, nothing went to the gate,
and the cap stays 16 by the maintainer's decision of the same day. The screen read this machine's clock, not the cap: see "Result". The rule was committed and pushed before
the run (`41f4b7df8`) and is unchanged; everything from "Result" down was added after.**

## Rule, written before the run

**The question.** x86 prefill attention takes up to 16 workers (`prefillAttnWorkersMax`). That cap was chosen on
2026-12-04 ([`ks12-x86-prefill-attn-cap-2026-12-04`](../ks12-x86-prefill-attn-cap-2026-12-04/README.md)) when a worker
took a fixed run of query heads, so the best cap followed how a model's heads divided over the workers. Since
[`pf8c-prefill-attn-units-2026-12-09`](../pf8c-prefill-attn-units-2026-12-09/README.md) the work is handed out in
(query head, row tile) units and that reason is gone. Is 16 still the right cap on a 16-core, 32-thread CPU, and does
the worker rule's unit count (`PrefillAttnWorkersK` holds the workers at the head count when the prompt is one row
tile) leave time on the table at 512 tokens?

**What the cap can change.** At 3,900 tokens the scratch budget (`PrefillAttnScratchBudget`, 256 MiB) already holds the
count near 22, 17 and 19 workers for the three models, so a cap of 24 or 32 adds few workers there. At 512 tokens the
unit count holds the two Qwen models at 14 and 12 workers whatever the cap, so their arms at 16, 24 and 32 run the same
count: they are this screen's reading of single-process noise. Each process prints the worker count it was given.

**Screen** (`screen.sh`, `grade.py`). One binary of `2be2205f9`, one process an arm, the cap set by the test hook:

- caps 12, 16, 24 and 32, on Qwen2.5-Coder-0.5B, Qwen2.5-Coder-1.5B and Phi-3-mini (Q4_K_M) at 512 and 3,900 tokens:
  24 processes, forward at 512 and backward at 3,900 so drift does not follow the cap;
- at 512 tokens on the two Qwen models, 16 and 24 workers forced through `GOINFER_PREFILL_ATTN_WORKERS`: 4 processes.

A process loads, warms up, runs one untimed pass at depth, then times `Generate(ids[:depth], 1)` to its first token:
twice at 512 tokens, once at 3,900. A cell's figure is the median of its readings.

**The pick.** For each cap, the geometric mean over the six cells of cap 16's time over its own. The pick is the smallest
cap whose geometric mean is within 2% of the best and which has no cell under 0.97.

| outcome | what follows |
|---|---|
| the pick is 16 | the cap stays; nothing is gated |
| the pick is another cap | it goes to the gate below against 16 |
| a forced arm is at least 1.05× its cell's cap-16 arm on both Qwen models, and that is outside the noise reading | counting units at the hand-out's row tile goes to the gate below, the forced count against the default |

**Gate** (`gate.sh`, `pairs.py`), only if the screen sends something to it. Four processes a cell, A F F A, the six
cells, matched pairs as in the earlier record: 4 pairs a cell at 512 tokens and 2 at 3,900, 18 in all. The forced arm
has its two cells only: 8 pairs. It is recommended when at least 17 of 18 pairs (all 8) are faster and no cell's median
is slower. Same bits: `TestPrefillAttnPoolInvariance`, and the hash harness on the three checkpoints at
both depths under each arm. Memory: each process's peak resident memory is reported; the worker scratch stays inside
the 256 MiB the load-time check reserves by construction, since the budget is not changed.

**A recommendation is not a merge.** The cap and the worker rule are defaults. A recommended change is opened as a pull
request without auto-merge, for the maintainer to decide.

**Design.**

- **Tier:** day. **Testing tier 1:** small real models at the two prompt lengths the earlier records use.
- **Machine:** an AMD Ryzen 9 5900XT (16 cores, 32 threads, 64 GB), `GOMAXPROCS` unset (32), which is what a user gets
  and what makes the cap bind; its frequency settings as found and printed in the log's header. The earlier record of
  the unit hand-out timed this machine at `GOMAXPROCS=12`, where the cap does not bind, so its seconds are not
  comparable with these.
- **Cell validity:** the repository's void rule through `repotool void-rule` (`cell.sh`): a process starts only with the
  1-minute load average not above 8.0 and the available memory not below its need, and is void when system swap grows
  at all while it runs. On top of it: all-CPU busy no more than 5% over 3 s, exit 0, every reading printed. In the
  screen a void process is listed and its arm is not graded. In the gate a void process voids its cell, which runs
  again whole once.
- **Reused readings:** none.
- **Instrument:** a `go test -c` binary of the decoder package with the harness file beside its tests
  (`pfaudit_test.go.txt`), one process a reading set.
- **Noise:** the noise registry has no entry for this harness. The screen picks from single processes, which is why a
  pick other than 16 decides nothing until the gate.
- **Stopping rule:** fixed. One screen; one gate for each thing the screen sends to it; no repeat because of how either
  reads.
- **Cost:** the screen about 60 minutes (28 processes, each waiting about a minute for the load average of the one
  before it to fall under the cap); a gate about 45 minutes. Each log opens and closes with its wall-clock time.

## Result

**The screen is not a reading of the cap.** All 28 processes were valid under the void rule (17:41:58 to 18:25:22 PST,
exclusive timing lock, no void, the longest wait for the load cap 83 s). But at `GOMAXPROCS` unset this machine, with
its clock boost on, is the case
[`ks9-x86-default-width-2026-12-03`](../ks9-x86-default-width-2026-12-03/README.md) describes: 32 busy threads make its
clock collapse. That record was not read before this design, and it should have been. The times show it. The 0.5B reads
512 tokens in 4.2 s here against 0.55 s at `GOMAXPROCS=12` the same morning
(`pf8c-prefill-attn-units-2026-12-09`), the 1.5B in 8.7 to 10.8 s against 1.58 s, and the 0.5B at 3,900 tokens in 8.1
to 10.0 s against 5.7 s.

**The noise reading settles it.** Five arms ran the same worker count as their cell's cap-16 arm, so they are the same
configuration run again. Their ratios to it span 0.990 to 1.244: the 1.5B at 512 tokens took 8.70, 9.57, 9.58 and
10.82 s with 12 workers every time. No difference between caps in the table is larger than that.

| cell | arm | workers | first token (s) | against cap 16 | busy CPUs | peak resident (MiB) |
|---|---|---:|---:|---:|---:|---:|
| 0.5B@512 | cap 12 | 12 | 4.451 | 0.943 | 26.8 | 611 |
| 0.5B@512 | cap 16 | 14 | 4.196 | 1.000 | 26.5 | 613 |
| 0.5B@512 | cap 24 | 14 | 4.208 | 0.997 | 26.6 | 611 |
| 0.5B@512 | cap 32 | 14 | 4.239 | 0.990 | 26.9 | 611 |
| 0.5B@512 | forced 16 | 16 | 4.345 | 0.966 | 26.9 | 612 |
| 0.5B@512 | forced 24 | 24 | 4.581 | 0.916 | 26.9 | 615 |
| 1.5B@512 | cap 12 | 12 | 8.698 | 1.244 | 28.5 | 1,355 |
| 1.5B@512 | cap 16 | 12 | 10.817 | 1.000 | 28.7 | 1,353 |
| 1.5B@512 | cap 24 | 12 | 9.582 | 1.129 | 28.5 | 1,361 |
| 1.5B@512 | cap 32 | 12 | 9.572 | 1.130 | 28.7 | 1,355 |
| 1.5B@512 | forced 16 | 16 | 10.205 | 1.060 | 28.6 | 1,367 |
| 1.5B@512 | forced 24 | 24 | 10.227 | 1.058 | 28.6 | 1,374 |
| phi3-mini@512 | cap 12 | 12 | 10.339 | 1.017 | 27.2 | 3,034 |
| phi3-mini@512 | cap 16 | 16 | 10.518 | 1.000 | 27.4 | 3,049 |
| phi3-mini@512 | cap 24 | 24 | 9.607 | 1.095 | 27.2 | 3,044 |
| phi3-mini@512 | cap 32 | 32 | 9.588 | 1.097 | 27.4 | 3,143 |
| 0.5B@3900 | cap 12 | 12 | 9.984 | 0.954 | 22.0 | 891 |
| 0.5B@3900 | cap 16 | 16 | 9.524 | 1.000 | 23.9 | 870 |
| 0.5B@3900 | cap 24 | 22 | 8.090 | 1.177 | 24.3 | 924 |
| 0.5B@3900 | cap 32 | 22 | 8.416 | 1.132 | 24.5 | 908 |
| 1.5B@3900 | cap 12 | 12 | 27.255 | 1.009 | 26.1 | 1,913 |
| 1.5B@3900 | cap 16 | 16 | 27.512 | 1.000 | 26.9 | 1,936 |
| 1.5B@3900 | cap 24 | 17 | 27.886 | 0.987 | 27.2 | 1,924 |
| 1.5B@3900 | cap 32 | 17 | 27.034 | 1.018 | 27.0 | 1,923 |
| phi3-mini@3900 | cap 12 | 12 | 82.106 | 0.832 | 26.0 | 6,386 |
| phi3-mini@3900 | cap 16 | 16 | 68.285 | 1.000 | 25.9 | 6,644 |
| phi3-mini@3900 | cap 24 | 19 | 83.200 | 0.821 | 27.2 | 6,310 |
| phi3-mini@3900 | cap 32 | 19 | 70.585 | 0.967 | 26.7 | 6,242 |

```
cap 12: geometric mean 0.992 over 6 cells, lowest cell 0.832
cap 16: geometric mean 1.000 over 6 cells, lowest cell 1.000
cap 24: geometric mean 1.027 over 6 cells, lowest cell 0.821
cap 32: geometric mean 1.053 over 6 cells, lowest cell 0.967
noise: 5 arms ran cap 16's worker count; their ratios to it span 0.990 to 1.244
PICK none (best geometric mean 1.053)
```

**By the rule:** no cap has a geometric mean within 2% of the best with no cell under 0.97, so there is no pick. The
outcome table has no row for that; it is read as its first row's effect without its claim: nothing is gated and the cap
stays 16, and this screen is no evidence that 16 is right.

**The worker counts are a result on their own.** They are what the rule gives at these shapes, whatever the clock: at
3,900 tokens a cap of 24 or 32 gives 22 workers on the 0.5B, 17 on the 1.5B and 19 on Phi-3-mini, because the scratch
budget holds them there; at 512 tokens the two Qwen models get 14 and 12, their head counts, at any cap of 16 or more.
So above 16 the cap can add at most six workers to a long prompt, and none to a one-tile prompt on a model with fewer
than 16 heads.

**What would answer the question.** The same screen on a steady clock: this machine with its clock boost off, which is
how the cap of 16 was chosen, or another x86 CPU with more than 12 cores that holds its clock. Boost is a system
setting and the maintainer's switch.

**Decision, 2026-12-09:** the cap stays 16 and the screen is not run again with boost off. Above 16 the cap has little
room to act while the scratch budget and the head count hold the worker count where the paragraph above says.

## Files

- `screen.sh`, `gate.sh`, `cell.sh`, `models.sh`: the runs.
- `grade.py`: the screen's table and pick. `pairs.py`: the gate's matched pairs.
- `amd64/screen.log`: every gate and reading of the screen. Its header's kernel release is cut to the version number.
- `pfaudit_test.go.txt`, `pfaudit_hash_test.go.txt`: the harness tests, copied beside the decoder package's tests as
  `pfaudit_test.go` and `pfaudit_hash_test.go` to build the binary with the `goinfer_testhooks` tag.
