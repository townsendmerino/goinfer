# IS-P53: results (2026-12-18, Ryzen 9 5900XT, RTX 2070 SUPER, compute 7.5)

Whisper large-v3-turbo and large-v3 now run their encoder and decoder in float16 on a compute 7.5 card. **Both gates PASS** by the rule registered before each run ([turbo](REGISTRATION.md),
[large-v3](REGISTRATION-large-v3.md)). This is the first time the f16 path ran on a card here (gap IS-D3): the earlier gates were on this same card, where the kernels did not load.

## What kept it at compute 8.0

A missing instruction, not a gate. `ptxas` refuses `mma.sync.m16n8k16` on f16 and the paired `cvt.f16x2.f32` below sm_80. The compute_75 module issues two `m16n8k8` for each; the compute_80 module is
byte-identical to before.

## Transcripts

Word errors, f32 / encoder in f16 / both in f16 (which ships). Every bar is against the same checkpoint's float32 path, in the same build.

| set | turbo | large-v3 |
|---|---|---|
| known, 73 clips, 1,150 words | 50 / 50 / 50 | 50 / 50 / 50 |
| fresh, 330 clips, 7,093 words | 306 / 306 / 306 | 313 / 311 / 313 |
| long, 6 inputs, 1,647 words | 97 / 97 / 97 | 503 / 499 / 499 |
| texts equal to f32's, both halves in f16 | 409 of 409 | 408 of 409 |
| values that are not finite | 0 | 0 |
| largest activation sampled (f16 holds 65,504) | 23 | 48 |

**Every text that differs.** Turbo: none. large-v3: long-1630, in both f16 arms, 25 errors to 21; one fresh clip (6455-66379-0003) with only the encoder in f16, 7 to 5, and equal again with both halves in f16.
The two checkpoints' equal 50 on the known clips is a coincidence: their float32 texts agree on 180 of the 415 inputs.

**Encoder cosine against float32, by position.** The lowest over all windows of a window's worst position / 100th worst / median:

| | turbo | large-v3 |
|---|---|---|
| known | 0.889325 / 0.999805 / 0.99999514 | 0.833186 / 0.999986 / 0.99999968 |
| fresh | 0.483405 / 0.999680 / 0.99999373 | 0.634478 / 0.999978 / 0.99999890 |
| long | 0.418478 / 0.999914 / 0.99999565 | 0.350904 / 0.999990 / 0.99999950 |
| stress | 0.983449 / 0.999894 / 0.99999595 | 0.989360 / 0.999994 / 0.99999965 |

The worst single positions are ones the encoder itself leaves unstable: on the known clips float32 against itself, its input moved by f16's rounding step, falls to -0.148 (turbo) and -0.116 (large-v3).

**Against transformers' float32 texts,** the 73 known clips: turbo 72 of 73 equal (73 of 73 in float32), WER difference 0.00; large-v3 73 of 73. That test detects the language and decodes without timestamps, so its
one changed text (1272-128104-0010) does not contradict the table above.

## Which checkpoints take it

The registration said "a checkpoint whose weights f16 holds exactly". That moved two checkpoints it did not mean to: whisper-small is stored as F32 and Voxtral's encoder as BF16, and f16 holds both exactly.
`TestAudioEncoder_realMatchesCPU` caught it (cosines 0.999005 and 0.999600 against a bar of 0.99999). The compute_75 build now also asks that the file store every tensor of that half as F16, which turbo's and large-v3's do, and
small and Voxtral are float32 on this card as before (0.999999991 and 0.999999995). Turbo's and large-v3's arithmetic did not change. Cards of compute 8.0 or newer keep the exactness check alone, so there small and
Voxtral take f16 and that test would be expected to fail; no such card is here to run it.

## Speed and memory (exploratory, no peer)

In process, turbo, 15 known clips, ten A B B A pairs each, medians. The encoder alone and both halves against float32:

| | f32 | encoder in f16 | both in f16 |
|---|---|---|---|
| whole pass | 10.52 s | 5.95 s, 1.77x | 5.51 s, 1.91x |
| encoder | 6.81 s | 2.24 s, 3.04x | 2.24 s, 3.04x |
| decoder steps | 1.30 s | 1.30 s | 0.93 s, 1.40x |

f16 was faster in 10 of 10 pairs of each.

Served, turbo, [`served_ab.py`](served_ab.py): ten pairs against main at `3abba979d`, each server started cold, medians. **15 clips are timed in each pass; text, tokens and segment times are compared on all 73 in the first
pair and on the 15 in the others, and are equal in all 20 passes.** Only the average log-probabilities move, by at most 0.00073.

| | main | f16 |
|---|---|---|
| 15 clips | 10.46 s | 5.46 s, 1.92x, faster in 10 of 10 |
| device memory | 3,794 MiB | 2,164 MiB |
| host memory, peak | 5,472 MiB | 5,482 MiB |

The first served run (`raw/served-first.*`) read the same times, 1.915x, and a host peak of about 6,146 MiB: the load then made a second host copy of the weights, which the f16 upload no longer does. Its "equal False"
is the log-probabilities, which that script compared as well; in the one pair whose outputs it kept, the 73 texts and tokens are equal.

**large-v3 on this card:** in float32 the resident encoder and the decoder do not both fit in 8 GB (the decoder's load runs out of memory, and the server then runs it on the CPU). In f16 both are resident in 4,391 MiB. Its speed was not timed.

## Deviations

- The stored-as-F16 condition was added after turbo's gate, as above.
- large-v3's gate took 96 minutes, not the 40 registered: its decoder has 32 layers, and its encoder streamed.
- Turbo's registration names its build commit by a new id: the branch's commit messages were edited after the run, before anything was pushed, and the tree is the same.
- The upload was changed after both gates' builds so that a load makes no second host copy of the weights. `TestUpHalf_chunks` holds the uploaded values to the same bits.

## Seen on the way, not changed here

On long-700 and long-1585 large-v3 loops in float32 and f16 alike, which is most of its 30% on the long inputs. On long-700 it writes " i" and timestamps about 300 times over, and the server's repetition guard does not retry.
`internal/runtime/whisper/longform.go:compressionRatio` measures token ids with the timestamps in, as transformers does: 200 ids of that loop read 2.50 against the threshold of 2.4, where the bare text reads 26.7.
OpenAI's own code measures the text.

## Files

`raw/`: each run's inputs, rows, log and grade. [`build_sets.py`](build_sets.py) makes the inputs, [`run.sh`](run.sh) and [`run-large-v3.sh`](run-large-v3.sh) run the harness ([`harness.patch`](harness.patch), not merged), [`grade.py`](grade.py) grades,
[`served_ab.py`](served_ab.py) times the server, and [`large-v3-clips.patch`](large-v3-clips.patch) is the transformers comparison for large-v3.
