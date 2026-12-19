# IS-P52 results: Qwen3-ASR's whole encoder on CUDA, 2026-12-18

**Verdict: G2 (text) FAILED, 58 word errors of 1,150 against a bar of 51. G1 (speed) and G3 (memory and defaults) are met.** By the registered rule the change does not merge as it
is. **The maintainer decided on 2026-12-18 to merge it with G2 failed:** the diagnosis below finds the front end right (cosine 0.999999995 or better on 73
clips) and the bar unlucky (ten noise seeds read 56 to 59, the CPU encoder 56). G2's verdict stays FAILED.

RTX 2070 SUPER 8 GB, driver 620.70.06, Ryzen 9 5900XT (16 cores), 62 GB. `qwen3-asr-0.6b` from local disk, int4 decoder with an int8 head, float32 encoder, greedy. 73 LibriSpeech
clips, 481 s of audio. Before is `main` at `bb8cbd991`, and `9976fc9d7` in the repeat.

**The speed to quote is the repeat's:** 15 clips in 2.51 s instead of 9.32 s, against a `main` whose CPU encoder had become faster while this change was open.

## The profile: the CPU's conv front end was the encoder step

Exploratory. `instrument.patch` is the phase clock, and `summarize.py raw` prints every phase. Two passes, 50.3 and 50.8 s of encoder step over the 73 clips:

| part of the step | ms, first pass | share |
|---|---|---|
| conv front end on the CPU, positions included | 48,460 | 96% |
| - of which the three GELUs | 31,823 | 63% |
| - of which the three convolutions' matmuls | 12,348 | 25% |
| layers on the device: launch and wait | 1,558 | 3% |
| projector on the CPU | 191 | 0.4% |
| upload, download, allocation | under 100 | 0.2% |

- Log-mel is outside the step: 0.22 s for all 73 clips. It is not worth work here.
- Nothing is rebuilt per clip. The first clip took 591, 569, 529 and 622 ms when sent four times, so its cost is the ordinary cost of its length, and it does not repeat as a load.
- llama.cpp's encoder took 1.86 s and 1.85 s for the same clips, read as the time between its "encoding" and "decoding audio" log lines.

## The change

The three Conv2d, the positions and the projector run on the device with the layers, in float32, with one upload and one download a clip. If they do not fit on the card the tower keeps
only its layers there, and it gives the front end's memory back if a long clip needs it; the load line says which.

**Batch size, chosen first by the registered rule:** 4 chunks. 73 clips took 2,631, 2,340, 2,057 and 2,003 ms at 1, 2, 4 and 8, the same in both orders; 4 is the smallest within 5% of
the fastest. It holds 156 MB on the card (8 would hold 260).

## The first served run

`served_ab.py`, 10 pairs, A B B A, 15 clips a pass. No pass was void.

| gate | before | after | read |
|---|---|---|---|
| G1 encoder step, median (range) | 14.75 s (14.51-14.96) | 0.544 s (0.542-0.547) | |
| G1 whole pass, median (range) | 17.29 s (17.02-17.49) | 2.98 s (2.97-2.99) | 10 of 10 pairs faster: **met** |
| G2 word errors of 1,150 | 51 | 58 | **FAILED** |
| G3 default flags | 4 KV slots | 4 KV slots | **met** |
| device memory, peak | 5,030 MiB | 5,186 MiB | reported |
| host memory, peak (median) | 2,648 MiB | 2,091 MiB | reported |

**At the default flags the encoder is still on the CPU on this 8 GB card, before and after.** The KV pool takes the room first, so a user on defaults gains nothing. The run above uses
`--ctx 4096`. Changing that is a change of default and is not made here.

After this run the notice printed when a long clip sends the front end back to the CPU moved from the tower to the server. No computation changed.

## The repeat against the newer `main` (Amendment 2)

#1921 spread this encoder's CPU side over the cores, so the same 10 pairs ran again, this change merged with it. Loads were 3.4 to 7.3 at the passes' starts, under the void line of 8.0; no pass was void.

| gate | before | after | read |
|---|---|---|---|
| G1 encoder step, median (range) | 7.33 s (7.17-7.40) | 0.543 s (0.540-0.547) | |
| G1 whole pass, median (range) | 9.32 s (9.17-9.43) | 2.51 s (2.50-2.51) | 10 of 10 pairs faster: **met** |
| G2 word errors of 1,150, not regraded | 51 | 58 | stays **FAILED** |
| G3 default flags | 4 KV slots | 4 KV slots | **met** |
| device memory, peak | 5,030 MiB | 5,186 MiB | reported |
| host memory, peak (median) | 2,648 MiB | 2,083 MiB | reported |

**The byte golden.** `TestTowerGolden_cuda` pins each tower's output bytes on this GPU and driver, and went red on Qwen3-ASR's one case, as it must when three stages move to the device. That one hash was recorded
again; the other 20 are unchanged, and the same test reads the case at cosine 1.000000000 against the CPU, its largest difference 2.2e-6 of the RMS.

## The diagnosis (Amendment 1)

`diagnose_test.go.txt`, in process at the server's defaults, all 73 clips; `diagnose_report.py` counts. The before and after arms gave the served texts on 73 of 73 clips each.

- **The front end is right.** Before against after: worst row cosine 0.999999995, largest relative difference of a clip 1.7e-5. Against the CPU encoder, after is 0.999999998.
- **58 is inside the noise.** The old encoder's output plus random noise of the same size, ten seeds:

| arm | word errors | texts unlike before's |
|---|---|---|
| before | 51 | 0 |
| after | 58 | 12 |
| CPU encoder, no device at all | 56 | 15 |
| noise, ten seeds, sorted | 56 57 57 57 57 57 58 58 59 59 | 10 to 16 |

By the registered reading, the rise is what any change this small does to this decoder. The bar of 51 was itself the odd value: all twelve other readings are 56 to 59. A bar taken from
one greedy pass of this int4 decoder cannot tell two encoders apart below about 8 errors. That the decoder's int8 activation rounding is what makes it this sensitive was the
hypothesis; this run shows the sensitivity, not its cause.

## The other audio towers

Neither gains from this change.

- **Gemma 4 (E2B)** has a similar split, milder. 15 clips, 145 s of audio, exploratory: host log-mel 1,241 ms, host subsampling 483 ms, device blocks 832 ms, host tail 117 ms. Log-mel is
  the largest part, about 46%.
- **Voxtral** shares Whisper's CUDA encoder, whose conv stem is already on the device. Its projector runs on the CPU; that was not measured.

## Left

- A G2 bar that can tell encoders apart: several noise seeds, or the float32 decoder.
- The ratio against llama.cpp, as its own run.
- Room for the encoder at the default flags on 8 GB: a change of default.
- Gemma 4's log-mel and subsampling on the host.
