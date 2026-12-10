# PF5c: 2,048-row prefill passes for Qwen3.6-35B-A3B at five fewer expert-cache slots (a reading, registered and read 2026-12-09)

**Status: read on 2026-12-09. Nothing changes: by a maintainer decision of 2026-12-09 the load keeps 56 slots and
1,024-row passes at `-ctx 32768`.** The decision was taken while this run was on the card, on the earlier reading and
an estimate of this one (r1 at about 56 s); the measured gain is larger (r1 53.1 s). `-moe-cache-slots 51` stays an
operator's choice. The result is the last section; everything above it is the registration as written.

Registered 2026-12-09 21:10 PST, before the run. Tier 1, by day, on an RTX 2070 SUPER, 8 GB. A reading for a maintainer decision:
it grades nothing and changes no default.

## Question

At `-ctx 32768` the load caps the expert cache at 56 slots a layer and has room for 1,024-row prefill passes. Asked for
51 slots (`-moe-cache-slots 51`), the same load has room for 2,048-row passes. What does that trade buy in prefill and
cost in decode, on the build without the upload overlap? An earlier reading (one served cell and one decomposition) was
taken on a build that carried the overlap, which hides part of the upload time this trade removes.

## Instrument

The binaries of the four-row expert kernel's gate (`docs/measurements/pf5b-cuda-expert-tile-2026-12-09/`), model from
`~/models` on NVMe, under the exclusive timing lock:

- **Decomposition:** `TestPrefillDecomp`, `-decomp.ctx 32768 -decomp.slots 51`, cold 2,048 and cold 16,384. Its
  56-slot arm is that record's `decomp-final.log`, not run again.
- **Served:** the four requests of the PF0 record, one cell at 51 slots and then one at 56. With that record's 56-slot
  cell (`served-f1.txt`) the order is 56, 51, 56.

## What is read

- Prefill: the unprofiled wall of each decomposition cell and the wall of r1, r2 and r3; the parts at cold 16,384.
- Decode: the time of the 63 tokens after the first in r4, at each slot count.
- Memory: peak device bytes live in a pass, the load's width banner, the cache's hits and misses a request.
- **Void:** the logits hash of a decomposition cell, or a response's text hash, differing between the slot counts (the
  pass width must not change a bit); or a cell started at a 1-minute load average over 8.

Decode is called resolved only if the 51-slot reading falls outside the range of every 56-slot cell read today on the
same four requests, on both sides of the bracket. Otherwise it is reported as not resolved.

## Cost

One load and four prefills for the decomposition (about 4 min), two served cells (about 6 min each): about 16 min.

## Result (read 2026-12-09, 21:11 to 21:24 PST)

Driver 620.70.06, under the exclusive timing lock; the 1-minute load average at each cell's start was 1.7 to 2.0
(`run.log`). No cell is void: both logits hashes and all four response hashes are equal at the two slot counts.

**Served** (wall seconds; `served-w2.txt`, `served-f2.txt`, and the expert kernel record's `served-f1.txt`), in run order:

| request | 56 slots (f1) | 51 slots (w2) | 56 slots (f2) | change |
|---|---|---|---|---|
| r1: cold 16,375 tokens | 62.28 | 53.11 | 62.21 | -14.7% |
| r2: 8,177 tokens appended at 16,376 | 39.95 | 35.37 | 39.89 | -11.4% |
| r3: 2,069 tokens appended at 24,554 | 11.61 | 10.52 | 11.59 | -9.4% |
| r4: the 26,623-token prompt again, 64 tokens out | 115.17 | 100.40 | 115.08 | -12.8% |
| decode: r4's 63 tokens after the first | 2.630 s (23.95 tok/s) | 2.727 s (23.10 tok/s) | 2.627 s (23.98 tok/s) | 3.7% slower |

- **Decode is resolved by the registered rule.** The 51-slot reading is outside the range of every 56-slot cell read
  on these requests today (2.627 to 2.652 s over six cells and five builds), on both sides of the bracket. It is one
  reading, after a 26,623-token prompt; decode on a short conversation was not read.
- **From these readings the trade breaks even at about one output token for every four new prompt tokens**: a prefill
  saves 0.37 ms a prompt token (cold 16,384) and decode costs 1.6 ms a token.

**Decomposition** (`decomp-51.log` against the expert kernel record's `decomp-final.log`; one run a cell, seconds):

| cell | 56 slots, 1,024 rows | 51 slots, 2,048 rows | change |
|---|---|---|---|
| cold 2,048 | 6.09 | 5.30 | -13.0% |
| cold 16,384 | 56.07 | 49.99 | -10.8% |

| part of cold 16,384 | 56 slots | 51 slots |
|---|---|---|
| expert uploads | 15.27 | 8.86 |
| expert kernels | 11.45 | 10.25 |
| dense projections | 10.89 | 12.50 |
| attention | 8.41 | 8.43 |
| shared expert | 5.83 | 5.78 |
| router | 2.81 | 2.69 |
| recurrence, fold, glue | 1.64 | 1.61 |

- **Where the gain comes from:** half as many passes re-upload the experts they miss half as often. Expert bytes
  uploaded fall from 140.9 GB to 81.1 GB, and cache misses from 83,372 to 47,894.
- **The dense projections are 1.6 s slower at the wider pass.** The cause was not looked for; it is the first thing to
  time if this trade is taken up again.
- **Memory:** peak device bytes live in a pass rise from 369.21 MiB to 674.31 MiB, inside the room the five slots a layer
  give back (the load reports 327 MiB free at 56 slots and 567 MiB at 51). The process's swap is 0 in every cell. Under
  the bit-identical speed rule the higher pass scratch alone keeps this from shipping as a default without a decision.

## Files

| file | what |
|---|---|
| `decomp-51.log` | the decomposition at 51 slots: cold 2,048 and cold 16,384 |
| `served-w2.txt`, `served-f2.txt` | the served cells at 51 and at 56 slots: wall, token usage, a hash of each response |
| `run.log` | each cell's start with the load average, free memory and device memory in use |
