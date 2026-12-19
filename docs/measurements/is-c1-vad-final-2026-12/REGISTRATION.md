# IS-C1: VAD that keeps the speech it found, on LibriSpeech dev-other (registration, 2026-12-18)

Registered before any run of this question on this data. The maintainer chose the change and this check on 2026-12-18, after the last one was AMBIGUOUS
(`docs/measurements/is-c1-vad-resume-2026-12/RESULTS.md`). The verdict is a recommendation: the default stays off until the maintainer changes it.

**Question.** With a decoded window of more than 1 s of the VAD's speech no longer dropped by Whisper's no-speech rule (#1922), does VAD on meet all five bars?

**Slice.** whisper-small, greedy, encoder and decoder on CUDA: an RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux; the checkpoint on
local NVMe. `backend/cuda/audio_tower_close_test.go:TestVAD_heldoutArms`, built at 2e40335c2 with `-trimpath` and `CGO_ENABLED=0`, sha256 `e78cf05b…f631`. It
fails if the device declines. These are whisper-small results on read speech.

**Arms,** one after the other on each input.
- **off:** today's default, the energy guard only.
- **on:** the last check's VAD arm with `internal/runtime/whisper/speechspans.go:SpeechKeepOver`, 1 s, chosen from used sets only
  (`docs/measurements/is-c1-vad-keep-2026-12/USED-SETS.md`). No rule changes after this merges.

**Data.** LibriSpeech dev-other (OpenSLR 12, CC BY 4.0), archive md5 `c8d0bcc9…7931`, the one OpenSLR publishes: 2,435 of its 2,864 utterances, all 33 speakers, 42,208 words.
`build_sets.py` found no speaker, utterance or text of an earlier VAD check in it. sha256 as it prints them: PCM `a58c38c1…b6c0`, clean `040f79e4…56f5`, quiet `c977d6db…ffd2`.
- **Clean:** each of those utterances.
- **Quiet:** the last check's recipe: 384 clips (2 shapes × 3 gaps × 4 fills × 16) from 576 utterances drawn once each, 9,811 words, seed 20261220, noise seed 80000 + k.

**Overlap with another measurement.** A float16 against float32 comparison ran 429 of dev-other's utterances through Whisper turbo and large-v3: 330 alone and 99 joined in six
long clips. No VAD, no whisper-small. Those 429 are left out one by one (`other-use.txt`), but the same 33 speakers read the rest. Only its utterance ids were read here, not its
transcripts or scores.

**Bars:** unchanged, on this set alone, by the held-out check's `grade.py`, unchanged.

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

The verdict stands whatever it is. dev-other is the last unused dev or test set of LibriSpeech, so no further check follows on this corpus.

Reported, not graded: the windows the new rule kept, and whether their text is right; inserted and wrong words on the quiet set; time per arm (exploratory).

**Known before this.** On the used sets the rule met the quiet bars, but of the five texts it changed on test-other only one came back as spoken; the lost-words bar does not count a wrong word.
Read set by set, dev-clean misses the clean difference (+0.108) and its interval (+0.228), and this rule does not touch that. So a pass is not expected with confidence.
`run.sh smoke` ran four used clips on the pinned binary, with the same VAD text as before.

**Stopping rule.** One run. No re-run to move the verdict, and no bar changed after data. A crash, or a device that declines,
is fixed and the run repeated whole, and RESULTS.md lists it.

`run.sh final`, under the timing lock held exclusively: about 45 minutes.
