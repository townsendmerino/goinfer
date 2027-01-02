# llama.cpp v1.3.0 `--moe-cache-fit` on a long prompt: the batch or the cache? (2027-01-01, RTX 2070 SUPER)

**An unregistered diagnostic reading. No row in `docs/benchmarks.md` is graded from it.** It follows the graded conversation of the same day
([peer refresh](../peer-refresh-llamacpp-1.3.0-2027-01/README.md)), where the flag put llama.cpp ahead of goinfer on all four requests but changed the cache and the prompt batch together.

Qwen3.6-35B-A3B, that conversation's first request (r1): a 16,375-token prompt, one token out. The later requests and the 26B were not taken apart this way.

**Answer.**

- **On this prompt llama.cpp's gain is the batch, not the cache.** Reading the prompt in 4,096-token pieces takes its default from 55.6 s to 14.5 s. Everything else the fit sets takes off another
  1.8 s, and about 0.6 s of that is the cache. The fit's cache with 512-token pieces is still 44.2 s.
- **goinfer gets from 31.0 s to 22.1 s the same way, with flags it already has,** and then stops: 21.3 s at 8,192. Its default on this model is 1,024 tokens.
- **goinfer is still behind llama.cpp at 4,096 tokens,** 22.1 s against 14.5 s. About 21 s of goinfer's work is left when uploads are set aside.
- **Generation in the fourth request** (r4: the earlier prompt again, 64 tokens out) is 40 ms a token against llama.cpp's 26. More than half of goinfer's token is spent before the expert cache is touched.

## (a) llama.cpp v1.3.0, r1, seconds

Order A B C D E E D C B A, a new server for each run.

| arm | settings | seconds | card, peak MiB |
|---|---|---|---:|
| defaults | 512-token pieces, memory-mapped weights, its own layer placement | 57.79, 53.41 | 6,098 |
| batch only | defaults plus `-ub 4096 -b 4096` | 14.50, 14.56 | 6,144 |
| batch and pinned memory, no cache (added) | `-cmoe -lm none -t 16 -tb 16 -ub 4096 -b 4096` | 13.34, 13.34 | 3,446 |
| `--moe-cache-fit` as it chose | the line above plus `--moe-cache-mib 2708 --moe-cache-host-mib 0 --moe-cache-cpu-share 0.00` | 12.76, 12.76 | 6,162 |
| the fit's settings, small batch | as the fit, with `-ub 512 -b 512` | 44.16, 44.15 | 5,464 |

The third arm was added because the fit also pins the host weights (`-lm none`), which would otherwise be counted as the cache's gain.

## (b) goinfer, r1, by prompt piece

`GOINFER_PREFILL_CHUNK` sets the piece for this path. `-prefill-chunk` (512) is another setting: it applies under batched decode, which this model does not use. Order 512 ... 8,192 and back,
a new server for each run. The reply was the same in every run.

| piece | slots a layer | scratch of a pass, MiB | seconds | expert uploads | uploaded, GiB | card, peak MiB |
|---:|---:|---:|---|---:|---:|---:|
| 512 | 52 | not read | 45.21, 45.17 | 213,117 | 351 | 6,834 |
| **1,024 (default)** | **52** | 232 | 30.98, 30.97 | 117,830 | 194 | 6,986 |
| 2,048 | 46 | 465 | 24.58, 24.62 | 64,949 | 107 | 6,890 |
| 4,096 | 40 | 930 | 22.12, 22.18 | 35,200 | 58 | 7,094 |
| 8,192 | 22 | 1,860 | 21.30, 21.28 | 19,539 | 32 | 7,114 |

- **Every row loads on the card, but only because the slots were lowered by hand** with `-moe-cache-slots`. At 2,048 with the automatic 52 slots the server loads, says "passes take up to 2048
  rows", and then uploads exactly as many experts as at 1,024 in the same 31.0 s, so its passes were halved. 4,096 with 42 slots fell back to 2,048's count (24.8 s). Both are untimed single tries.
- **With 46 slots no piece setting should be needed:** the load banner then picks 2,048 by itself. That was read from the banner, not run without the variable.
- **Uploads** are the server's own miss count; the GiB are that count times 1.69 MiB, the size from the profile's trace. The scratch figures are `PrefillScratchBytes`; the banner's own figure is
  higher (297 MiB at 1,024, 529 at 2,048) because it adds the attention span at the full context.

**Where the time goes,** one profiled pass each, seconds:

| | 1,024, 52 slots | 4,096, 40 slots |
|---|---:|---:|
| whole prompt, not profiled | 30.6 | 22.1 |
| dense layers' matrix work | 2.7 | 2.7 |
| attention | 2.7 | 2.6 |
| recurrent layers | 1.1 | 1.1 |
| mixture-of-experts part, uploads overlapping | 23.9 | 15.2 |
| its parts one at a time: routing | 2.8 | 2.7 |
| its parts: **uploads** | **18.2** | **5.4** |
| its parts: **experts' compute** | **12.2** | **9.9** |
| its parts: shared expert | 1.8 | 1.7 |
| its parts: fold | 0.3 | 0.3 |

Uploads run at about 10.5 GiB/s in both. At 1,024 they are the longest thing. At 4,096 everything that is not an upload adds up to about 21 s, which is where the 8,192 row lands.

## (c) goinfer, r4's decode: 2.57 s against 1.60 s

| | goinfer | llama.cpp `--moe-cache-fit` |
|---|---:|---:|
| ms a token, the peer refresh's servers | 40.0 | 26.2 |
| tokens written | 64 | 60 |

The gap is decode speed: 14 ms a token is 0.9 of the 0.97 s. `GOINFER_MOE_CACHE_PROF` is not printed by the server, so the split was read in a test that loads the model with the server's flags. It
ran at 41.2 ms a token, against 40.5 without the profiler.

| part of a token | ms |
|---|---:|
| before routing: attention, recurrent layers, projections, router | 21.2 |
| routing round trip (stall 0.3, host 0.4, upload enqueue 1.9) | 2.9 |
| routed experts, including the wait for their uploads (180 MiB a token) | 14.7 |
| shared expert | 1.1 |
| final norm and output head | 1.2 |

- The upload enqueue is the time to queue the copies, not to make them. 180 MiB at the prompt's 10.5 GiB/s would take about 17 ms, so the copies overlap other parts and waiting for them is
  probably most of the experts' 14.7 ms. That was not measured apart.
- **The 21.2 ms comes first.** With no misses at all goinfer would still be near llama.cpp's whole 26 ms. This run does not split it further. At 26,623 tokens of context attention is the likely
  part, which a decode at a short context would show.

## What this leaves open for goinfer

- **Wider prompt passes** cost expert slots. 4,096-token passes need 930 MiB of scratch instead of 232, here taken from 12 of the 52 slots a layer, which also lowers the hit rate while
  generating. That cost was not timed.
- **Wider passes alone stop at about 21 s here.** Going lower needs less compute in the mixture-of-experts part, and this reading has no candidate for that.

## Conditions

- The goinfer server is the peer refresh's binary (`e0e51e4d0`); the profiles are a test build of the same code with [`profile_test.go.txt`](profile_test.go.txt) overlaid. No product code changed.
- Timed 18:19 to 18:46 PST under the exclusive timing lock, on the peer refresh's machine, driver and checkpoint (local NVMe). Two runs a cell, with no grading
  rule set beforehand. Load 1.1 to 2.5 at every cell's start. No server swapped and no cell was void.
- **The 4,096 profile's test process had 2,362 MiB in swap when it ended.** Its unprofiled pass (22.05 s) matches the served runs, so its split is kept, but read it as a guide.
- The photo server's machine-learning container was running and was left alone. No kernel error was logged.
- llama.cpp's one token came back as empty text in every arm, so its replies were not compared. goinfer's were.
- One profiled pass a column; the profiler waits between parts, so the parts add up to more than the real time.

## Files and rerun

`raw/llama/`, `raw/goinfer/` and `raw/smoke/` (the untimed tries) hold each server's log and `cells.jsonl` (full command, environment, load, memory, seconds); `raw/profile-*.log` are the
profiles. The home directory is written as `~` in them. [`drive.py`](drive.py) runs the cells and [`goinfer.sh`](goinfer.sh) the goinfer half; both expect the original directory layout.

```sh
repotool timing-lock run --label llama-r1 -- python3 drive.py raw/llama \
  L-def L-ub4096 L-fit L-fit-ub512 L-nocache-pinned-ub4096 L-nocache-pinned-ub4096 L-fit-ub512 L-fit L-ub4096 L-def
# overlay.json maps backend/cuda/lc4c_test.go to profile_test.go.txt
go test -c -overlay overlay.json -tags 'cuda goinfer_testhooks' -o lc4c.test ./backend/cuda
repotool timing-lock run --label goinfer-r1 -- bash goinfer.sh
```
