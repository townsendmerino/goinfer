# PF5c: 2,048-row prefill passes for Qwen3.6-35B-A3B at five fewer expert-cache slots (a reading, registered 2026-12-09 21:10 PST)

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
