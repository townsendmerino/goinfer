# PF8d, arm G: the activation and row fan-out at up to 16 workers off arm64

<!-- citations-at: 59d94495e -->

**Status: the window ran on 2026-12-09 and all four conditions hold (18 of 20 pairs, 1.010× to 1.048× a cell), so by
the table below the cap is recommended. It changes a worker cap, so it is opened for the maintainer and is not merged by
this record's rule. The rule was written and pushed before the window.**

**Merged as goinfer #1689 on 2026-12-09 with the maintainer's approval of the cap.**

**The decision.** Whether CPU prefill on amd64 takes commit `59d94495e` (`activationFanoutWorkers`: `GOMAXPROCS` up to
the architecture's `activationFanoutWorkersMax`, 16 off arm64 and 6 on it, never under 6; it sets how many goroutines
the activation's fan-out and `parallelRows` split over), against arm F, `3bc142bfd`, where the count is 6 everywhere.
The price and the reason are in `README.md` beside this file: on a Ryzen 9 5900XT at 12 threads the prefill activation
runs on 5.3 to 5.6 of 12 CPUs and is 1.2% to 4.6% of a prefill's wall time.

**Rule.** `README.md`'s four-condition rule and design, on the amd64 machine, with G for the new build and F for the
old one: the same window, cells, pairing and validity. Same bits by PF8c's `hash.sh` at `GOMAXPROCS` 12 and 32, with
`dec-cap.test` as the new build against `dec-base.test`; the fixture tests are `TestParallelElementwise_prefillThreshold`
(the activation at 6, 12 and 16 shards) and `TestActivationFanoutWorkers_cap`. Memory by the one-prompt processes at
3,900 tokens, arm G against arm A. At least 18 of the 20 matched G-against-F pairs faster. It replaces the constant.

| outcome | what is reported to the maintainer |
|---|---|
| all four hold | the cap is recommended |
| 16 or 17 of 20 pairs, and no cell's median slower | not decided: the cap neither helps nor costs reliably at 12 threads |
| a hash differs, memory is higher, fewer than 16 of 20, or a cell's median slower by more than 1% | the cap is not recommended |

**What this window cannot say.** The cap is 16, and the window runs at 12 threads (the machine's default of 32 threads
is in its clock collapse with boost on), so 12 workers are timed, not 16. On arm64 nothing changes and nothing is run.

## Result

The same window as arm F (`amd64/window.log`, 18:40 to 19:15 PST, Ryzen 9 5900XT at `GOMAXPROCS=12`, 60 valid
processes of 60). `pairs.py amd64/window.log F G md`:

| cell | F ms | G ms | median ratio | pairs (F / G) | faster | busy CPUs F → G |
|---|---|---|---|---|---|---|
| 0.5B @3,900 | 5511.6 | 5422.5 | 1.018× | 1.006, 1.017, 1.019, 1.020 | 4 of 4 | 10.71 → 10.90 |
| 1.5B @3,900 | 13731.6 | 13450.0 | 1.020× | 1.015, 1.017, 1.041, 1.023 | 4 of 4 | 10.85 → 11.13 |
| 0.5B @512 | 518.4 | 507.5 | 1.048× | 0.990, 1.063, 1.056, 1.041 | 3 of 4 | 9.80 → 10.09 |
| 1.5B @512 | 1527.1 | 1486.5 | 1.026× | 1.007, 1.037, 1.062, 1.016 | 4 of 4 | 10.46 → 10.77 |
| Phi-3-mini @512 | 4208.1 | 4138.1 | 1.010× | 1.006, 1.000, 1.037, 1.013 | 3 of 4 | 10.08 → 10.24 |

**18 of 20 pairs faster.** No cell's median is slower. Two cells (0.5B @3,900 at 1.018× and Phi-3-mini at 1.010×) are
under the default speed bar of 1.02×, which the four-condition rule overrides for a bit-identical change. Against the
base, F and G together are 1.055× to 1.128× a cell, 20 of 20 pairs.

| condition | reading | holds |
|---|---|---|
| same bits | `hash.sh`: 24 of 24 hashes identical in the base and the G build, `GOMAXPROCS` 12 and 32 (`amd64/hash-G.log`) | yes |
| memory not higher | G's median against the base's: 1.0007 and 1.0018 (0.5B, huge pages on and off), 1.0008 and 1.0012 (1.5B); the limit is 1.01 | yes |
| at least 18 of 20 pairs | 18 of 20 | yes, at the bar |
| replaces code | the constant becomes `activationFanoutWorkers`; no switch | yes |

Go's counters in the timed prefills: allocations rise again with the wider fan-out (0.5B @3,900: 19,143 → 21,458); the
bytes allocated move by 0.4 MiB or less.

**For the maintainer.** By the outcome table the cap is recommended on amd64. What it does not show is in the paragraph
above: 12 workers were timed, not 16, and nothing was timed at the machine's default of 32 threads.
