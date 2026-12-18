# IS-C1: VAD with a new window after a long pause, on unused speech (registration, 2026-12-18)

Registered before any run on this data. The maintainer approved the check on 2026-12-18, after the held-out one was AMBIGUOUS
(`docs/measurements/is-c1-vad-heldout-2026-12/RESULTS.md`). The verdict is a recommendation: the default stays off until the maintainer
changes it, whatever this says.

**Question.** With 2 s or more of cut pause starting a new Whisper window (#1886), does VAD on keep the words it lost, and the rest of its result?

**Slice.** whisper-small, greedy, encoder and decoder on CUDA: an RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux; the checkpoint on
local NVMe. `backend/cuda/audio_tower_close_test.go:TestVAD_heldoutArms`, built at 5a75c2378 with `-trimpath`, sha256 `96b0abbd…f3f7`. It fails
if the device declines. These are whisper-small results on read speech.

**Arms,** one after the other on each input, as before but for the split.
- **off:** today's default, the energy guard only.
- **on:** the held-out check's VAD arm (300 ms of padding, at most 1000 ms of zeros between joined spans) with
  `internal/runtime/whisper/speechspans.go:SpeechSplitPause`, 2 s. It was chosen from the mechanism and test-clean's pauses
  (`docs/code-notes/whisper.md`), and is not changed after this.

**Data.** LibriSpeech dev-clean (OpenSLR 12, CC BY 4.0), archive md5 `42e2234b…00a1`, the one OpenSLR publishes. `build_sets.py` leaves out
speaker 1272, whom the first checks heard, and speaker 1462, who reads texts test-clean has: 2,536 utterances, 38
speakers, 51,886 words. sha256 as it prints them: PCM `f94313f3…1eb4`, clean `45491a0e…33d5`, quiet `8ced188d…f57a`.
- **Clean:** every utterance.
- **Quiet:** the held-out recipe (2 shapes × 3 gaps × 4 fills) with 16 repeats for 8: 384 clips, 192 of each shape, from 576 utterances
  drawn once each, 11,716 words, seed 20261218, noise seed 60000 + k. Twice the clips because the lost-words bar compares two counts near 30.

**Bars:** the held-out check's, by its `grade.py`, unchanged.

| | bar |
|---|---|
| clean difference | WER(on) − WER(off) ≤ +0.10 points |
| clean interval | upper end of its 95% interval ≤ +0.20 points (by speaker, 10,000 draws) |
| clean edge words | clips losing a first or last word: on − off ≤ 0.5% of clips |
| quiet invented runs | clips with ≥ 3 invented words in a row: on ≤ half of off, and off has at least one |
| quiet lost words | on ≤ off × 1.10 |

- **PASS** (`RECOMMEND DEFAULT ON`): all five are met. The maintainer is asked whether to turn it on.
- **FAIL** (`KEEP OFF`): the clean difference or the clean edge words bar is missed.
- **AMBIGUOUS → parked:** anything else. No further check is proposed unless the saved tokens name a new cause.

Reported, not graded: windows decoded and time per arm (exploratory), and where lost words fall by shape.

**Stopping rule.** One run. No re-run to move the verdict, and no bar changed after data. A crash, or a device that declines,
is fixed and the run repeated whole, and RESULTS.md lists it.

**Known before this.** On the held-out quiet set, already used, the on arm lost 28 words and the off arm 31 (#1886). `run.sh smoke` ran 12 of those inputs on the pinned binary, with the same texts, tokens and windows.

`run.sh window`, under the timing lock held exclusively, by day: about 50 minutes.
