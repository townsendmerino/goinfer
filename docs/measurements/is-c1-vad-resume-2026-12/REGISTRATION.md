# IS-C1: VAD that goes on after an early stop, on unused speech (registration, 2026-12-18)

Registered before any run on this data. The maintainer chose the change and this check on 2026-12-18, after the last one was a FAIL
(`docs/measurements/is-c1-vad-window-2026-12/RESULTS.md`). The verdict is a recommendation: the default stays off until the maintainer changes it.

**Question.** With the next window starting where Whisper's text stopped when the VAD has more than 3 s of speech left (#1902), does VAD on meet the bars it missed?

**Slice.** whisper-small, greedy, encoder and decoder on CUDA: an RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux; the checkpoint on
local NVMe. `backend/cuda/audio_tower_close_test.go:TestVAD_heldoutArms`, built at 82d22875d with `-trimpath` and `CGO_ENABLED=0`, sha256 `a7fb4eb3…5e2f`. It
fails if the device declines. These are whisper-small results on read speech.

**Arms,** one after the other on each input.
- **off:** today's default, the energy guard only.
- **on:** the last check's VAD arm (300 ms of padding, at most 1000 ms of zeros between joined spans, a new window after 2 s of cut pause) with
  `internal/runtime/whisper/speechspans.go:SpeechResumeLeft`, 3 s, chosen from used sets only (`docs/code-notes/whisper.md`) and not changed after this.

**Data.** LibriSpeech test-other (OpenSLR 12, CC BY 4.0), archive md5 `fb5a5037…3135`, the one OpenSLR publishes: all 2,939 utterances, 33 speakers,
52,343 words. `build_sets.py` found no speaker, utterance or text of an earlier check in it. sha256 as it prints them: PCM `47f8b176…53ee`, clean `1e5206e0…59f6`,
quiet `f076992c…c2af`. It is the harder half of LibriSpeech, so both arms will make more errors than before; the bars are differences.
- **Clean:** every utterance.
- **Quiet:** the last check's recipe: 384 clips (2 shapes × 3 gaps × 4 fills × 16) from 576 utterances drawn once each, 9,775 words, seed 20261219, noise seed
  70000 + k.

**Bars:** unchanged, by the held-out check's `grade.py`, unchanged.

| | bar |
|---|---|
| clean difference | WER(on) − WER(off) ≤ +0.10 points |
| clean interval | upper end of its 95% interval ≤ +0.20 points (by speaker, 10,000 draws) |
| clean edge words | clips losing a first or last word: on − off ≤ 0.5% of clips |
| quiet invented runs | clips with ≥ 3 invented words in a row: on ≤ half of off, and off has at least one |
| quiet lost words | on ≤ off × 1.10 |

- **PASS** (`RECOMMEND DEFAULT ON`): all five are met. The maintainer is asked whether to turn it on.
- **FAIL** (`KEEP OFF`): the clean difference or the clean edge words bar is missed.
- **AMBIGUOUS → parked:** anything else.

Whatever it says, no further check of this arm is proposed without a new cause. Of LibriSpeech's dev and test sets only dev-other is left unused.

Reported, not graded: how often a window resumed and what it added, from the saved tokens and windows; windows and time per arm (exploratory).

**Known before this.** A pass is not expected with confidence. Without its one early stop the last check's clean difference was +0.093, and the rule fires too rarely to
move the rest. On used clips it mended one and made one worse (#1902). `run.sh smoke` ran four used clips on the pinned binary: the first is whole
again, the second repeats its end, as expected.

**Stopping rule.** One run. No re-run to move the verdict, and no bar changed after data. A crash, or a device that declines,
is fixed and the run repeated whole, and RESULTS.md lists it.

`run.sh resume`, under the timing lock held exclusively, by day: about 55 minutes.
