# PF8e: the x86 prefill attention worker cap, screened again after the unit hand-out

<!-- citations-at: 2be2205f9 -->

**Status: registered on 2026-12-09, before the screen. The results are added below the rule once it has run; the rule is
not edited after this commit.**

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

## Files

- `screen.sh`, `gate.sh`, `cell.sh`, `models.sh`: the runs.
- `grade.py`: the screen's table and pick. `pairs.py`: the gate's matched pairs.
- `pfaudit_test.go.txt`, `pfaudit_hash_test.go.txt`: the harness tests, copied beside the decoder package's tests as
  `pfaudit_test.go` and `pfaudit_hash_test.go` to build the binary with the `goinfer_testhooks` tag.
