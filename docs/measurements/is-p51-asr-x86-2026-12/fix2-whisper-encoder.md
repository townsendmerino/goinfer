<!-- citations-at: c5ea06b04 -->
# IS-P51, fix 2: the Whisper encoder's light steps use every core

Exploratory, 2026-12-18, 17:36 to 19:48 PST, Ryzen 9 5900XT, boost on. The bar, set before the run: the same text on 73 of 73 clips, a median of 1.05x or better, at least
9 of 10 pairs faster, and at most about 20 MiB more host memory. **Whisper large-v3-turbo passes on all four. Whisper small misses the speed bar at the default width
(1.021x).** `CLAUDE.md` § "Measurement discipline" lets a bit-identical speed change ship under its bar on four conditions, taken in turn below.

**The change.** In the encoder that Whisper and Voxtral share, the layer norms, the attention's copies of each head, the bias added after each product and the residual sums ran on one
core. They now run over all the cores, in separate blocks of rows. No arithmetic changed. `TestWhisperWalkBlock_coresKeepTheBits` holds a whole layer to the same bits on 1, 2, 3, 7
and 32 cores, and four planted errors each made it fail.

## Served

`/v1/audio/transcriptions`, `--backend cpu`, a fresh server each pass, A B B A. Before is `21cc560f0`, after the same tree with the change (`2afa78ead`).

| model | threads | clips timed | before, median | after, median | before ÷ after, median of pairs | pairs faster | host peak, after − before, median |
|---|---|---:|---:|---:|---:|---:|---:|
| large-v3-turbo | 32, the default | 3 (28.2 s) | 31.9 s | 20.8 s | **1.529x** (1.496 to 1.568) | 10 of 10 | −32.1 MiB |
| small | 32, the default | 15 (145.2 s) | 53.1 s | 52.1 s | **1.021x** (1.002 to 1.107) | 10 of 10 | +2.4 MiB |

- **Text:** equal on 73 of 73 clips on both models, with the same tokens, times and log-probabilities.
- **The other models that share the code.** Qwen3-ASR shares the norm and the projection: 73 of 73 texts equal at 12 threads. Voxtral Mini shares the encoder: its output is the same to the
  bit on 73 of 73 clips ([`raw/fix2-voxtral-encoder-sha256.txt`](raw/fix2-voxtral-encoder-sha256.txt)), and its decoder is untouched. Neither was graded on speed.

## The four conditions

1. **Bit-identical outputs:** the test, the 73 texts and Voxtral's encoder output above.
2. **Memory not higher:** **not met to the letter.** One 30 s window allocates 0.79 MB more on small (929.0 against 928.2 MB, +0.09%) and 3.1 MB more on turbo (3,825.9 against 3,822.8 MB, +0.08%) at 32
   threads, and 0.33 and 1.3 MB more at 12. It is the bookkeeping of the extra goroutines, garbage at once; no buffer was added. The served peak is +2.4 MiB on small, where the old build's own
   passes span 25 MiB, and −32.1 MiB on turbo, lower in 10 of 10 pairs ([`raw/fix2-alloc.txt`](raw/fix2-alloc.txt), [`fix2-alloc_test.go.txt`](fix2-alloc_test.go.txt)).
3. **At least 9 of 10 timed pairs faster:** 10 of 10 on each model.
4. **It replaces code:** the one-core loops are gone; there is no switch and no second path.

## Why small gains so little at 32 threads

In process, three clips, means of the passes ([`raw/fix2-phases-cap.txt`](raw/fix2-phases-cap.txt)), in ms:

| | small, 32 threads | | small, 12 threads | |
|---|---:|---:|---:|---:|
| | before | after | before | after |
| norms, copies, biases, sums | 1,910 | 458 | 1,271 | 303 |
| projections' products | 1,812 | 2,984 | 1,525 | 1,246 |
| everything else | 6,398 | 6,085 | 5,767 | 5,639 |
| **total** | **10,120** | **9,527** | **8,563** | **7,188** (1.19x) |

At 32 threads the steps that were changed got four times faster, and the products beside them slowed by almost as much. At 12 threads, where this box holds its clock, the products did not slow. That
fits the clock collapse in [`README.md`](README.md): the one-core stretches were rest for the other cores. The clock itself was not read in these passes, so it is the likely cause and not a shown one.

**Fewer cores for the light steps did not help.** With at most 4 or 8 of them, small's means were 9,357 and 9,567 ms, inside the spread of single passes (8,700 to 10,268), and turbo
lost: 23,900 and 22,155 ms against 21,038 with no limit. So there is no limit.

## Conditions

Exclusive lock, photo server paused, 1-minute load at most 8.0 at every pass's start, no void pass, no swap, at least 59 GB available. Harness: [`served_ab.py`](served_ab.py); phases:
[`fix2-phases.sh`](fix2-phases.sh), [`fix2-phases.py`](fix2-phases.py), with the phase clock and the limit in [`fix2-instrument.patch`](fix2-instrument.patch). Passes: `raw/fix2-*`. Not measured: any other CPU, arm64, and the peer in the same session.
