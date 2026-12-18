# IS-C1: VAD that goes on after an early stop, on unused speech (results, 2026-12-18)

**Verdict: AMBIGUOUS → parked. The default stays off.** Clean speech is no worse with the VAD on, and meets all three of its bars. On the quiet set it lost 190 words against 126 with it off; the bar allowed 138. Most of that is a cause none of the
checks had shown: speech the VAD found and Whisper wrote down, then dropped as silence.

Registered in `REGISTRATION.md` here (#1909), merged at 11:33 PT, before the run. The graded run was 2026-12-18, 13:26–14:16 PT. An RTX 2070 SUPER, 8 GB,
driver 620.70.06, Linux; whisper-small (`model.safetensors` sha256 `1d773488…596b`) from local NVMe, encoder and decoder on CUDA, greedy. **These are
whisper-small results on read speech.**

**One failed start, as the registration requires it listed:** at 12:27 PT the run stopped after 2 s, before any transcript, because the manifests held relative audio
paths. The paths were made absolute, the registered sha256 (computed without them) still matched, and the run was repeated whole.

| | VAD off (today) | VAD on | bar | |
|---|---|---|---|---|
| clean difference, 2,939 clips, 52,343 words | 8.968% | 8.903% | ≤ +0.10 points | **−0.065: met** |
| clean interval, 95%, by speaker | | [−0.313, +0.148] | upper end ≤ +0.20 | met |
| clean edge words, clips losing a first or last word | 70 | 80 | on − off ≤ 0.5% of clips | +0.34%: met |
| quiet clips with ≥ 3 invented words in a row, of 384 | 72 | 7 | on ≤ off / 2 | met |
| quiet lost words, of 9,775 | 126 | 190 | on ≤ off × 1.10 | **NOT MET** |

Reported, not graded: 2,052 of the 2,939 clean texts are identical between the arms, and inserted words on the quiet set fall from 3,367 to 121.

## The early-stop rule hardly came into play

It fired in no clean clip and in one quiet one, where it helped: 13 errors with the VAD off, 2 with it on. So the clean result is not its doing: this set had no such
stop to mend, and the last check's had one in 2,536.

## Where the 64 extra lost words are

Read from the saved windows after the verdict (`lost.txt`); it explains the miss and does not change it.

- **57 of them are speech dropped as silence.** In six clips with the VAD on, a window was decoded and then thrown away, because its average log-probability was under −1 and
  its no-speech probability over 0.6. Those clips lose 59 words, and 2 with the VAD off. Five of the six are two-utterance clips whose
  second, hard to make out, has a window to itself after the long pause; they hold all 57. The log-probabilities are saved (−1.04 to −1.50). The no-speech probabilities are not: that they were
  over 0.6 follows from each window stopping after one attempt, which under −1 only this rule does.
- That rule is Whisper's own guard against writing text for silence. Here it overrules the VAD, which had found speech in those windows.
- In the worst, `r227`, the language was also detected wrongly (the text is Danish) from the first utterance. With the VAD off it was not.
- The other 7 are spread: 33 clips lose more with the VAD on and 14 lose fewer.
- **Without those 57 the count would be 133, inside the bar.** That is not a pass.

## Cost (exploratory)

| | windows decoded, off / on | transcription time, off / on |
|---|---|---|
| clean, 5.3 h | 2,949 / 2,950 | 1,165 s / 1,168 s |
| quiet, 384 clips | 1,128 / 579 | 346 s / 218 s |

## What this leaves

- The default stays off and `chunking_strategy` stays opt-in. Both fixes stay in that path: each mends a loss seen on real clips, and nothing here counts against them.
- **A possible next step, for the maintainer to decide, untested:** when the VAD's spans are used, do not drop a decoded window as silent. The VAD has already answered that question.
  The risk is text invented on noise the VAD takes for speech, which the quiet set's invented-runs bar would show. It can be tried first on the sets already used.
  It would need its own registration; dev-other is the one LibriSpeech dev or test set left.

## Files

- `grade.txt`: the held-out check's `grade.py` on these files. Re-run on the committed copies, it is byte-identical.
- `clean-out.jsonl.gz`, `quiet-out.jsonl.gz`: every transcript, with tokens, windows and the VAD's spans. `clean.log`, `quiet.log`: progress.
- `clean.jsonl`, `quiet.jsonl`: the inputs, the audio's directory removed; their registered sha256 still matches.
- `lost.py`, `lost.txt`: the breakdown above.
