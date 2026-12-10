# PF8d, arm G: the activation and row fan-out at up to 16 workers off arm64

<!-- citations-at: 59d94495e -->

**Status: registered on 2026-12-09, before any timed window. This changes a worker cap, so it is opened for the
maintainer whatever it reads, and is not merged by this record's rule.**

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
