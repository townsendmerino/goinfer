# IS-C1: VAD with a new window after a long pause, on unused speech (results, 2026-12-18)

**Verdict: FAIL. Keep the VAD off by default.** The new window does what it was built for: speech after a long pause is no longer lost. But on clean
speech the VAD raised the word error rate by 0.231 points against a bar of 0.10. The new window has no part in that: no
clean clip has a pause long enough to start one.

Registered in `REGISTRATION.md` here (#1889), merged at 07:05 PT, before the run. One run on 2026-12-18, 07:09–07:55 PT, with no crash, no declined
load and no re-run; everything pinned matched its sha256. An RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux; whisper-small (`model.safetensors` sha256
`1d773488…596b`) from local NVMe, encoder and decoder on CUDA, greedy. **These are whisper-small results on read speech.**

| | VAD off (today) | VAD on | bar | |
|---|---|---|---|---|
| clean difference, 2,536 clips, 51,886 words | 3.833% | 4.065% | ≤ +0.10 points | **+0.231: NOT MET** |
| clean interval, 95%, by speaker | | [+0.023, +0.568] | upper end ≤ +0.20 | **NOT MET** |
| clean edge words, clips losing a first or last word | 22 | 26 | on − off ≤ 0.5% of clips | +0.16%: met |
| quiet clips with ≥ 3 invented words in a row, of 384 | 61 | 1 | on ≤ off / 2 | met |
| quiet lost words, of 11,716 | 79 | 75 | on ≤ off × 1.10 | met |

Reported, not graded: 2,030 of the 2,536 clean texts are identical between the arms, and inserted words on the quiet set fall from 2,131 to 41.

## The quiet set: the fix holds

The 192 clip-gap-clip inputs lose 52 words with the VAD on and 59 with it off, and the most any one loses with it on is 6. In the held-out
check 25 of 96 lost their whole second utterance.

## The clean set: where the 120 extra errors are

Read from the saved tokens after the verdict; it explains the miss and does not change it.

- **One clip is 72 of them.** `422-122949-0009` is 24 s of unbroken speech. With the VAD on the text is "Or he will even say," and ends on a
  single timestamp, so the loop passes over the other 22 s. The VAD kept all of that speech and cut only the clip's
  edges. It is the same early stop as after a long pause, with no pause. With the VAD off the same clip is whole.
- **The other 120 − 72 = 48 are spread:** 101 clips are worse by 246 errors in all and 91 better by 126. The next worst lost its first 16 words,
  one lost 10 to a garbled middle, and in one 6-word clip (`6313-76958-0023`) the VAD found no speech at all.
- **Without that one clip the difference would be +0.093,** inside the bar. That is not a pass: the bar was set for rates, a stop that
  loses most of a clip is the harm it is there to catch, and nothing says how often it happens beyond one in 2,536 here. The
  held-out check, with the same padding and gap, gave +0.015 on test-clean, where no such clip turned up.

## Cost (exploratory)

| | windows decoded, off / on | transcription time, off / on |
|---|---|---|
| clean, 5.1 h | 2,547 / 2,546 | 1,056 s / 1,057 s |
| quiet, 384 clips | 1,128 / 579 | 353 s / 238 s |

A `go vet` ran on the same machine for part of 07:09:04–07:10:15, outside the timing lock. It can have touched only the first of these times, not a text or a count,
so nothing was re-run.

## What this leaves

- The default stays off and `chunking_strategy` stays opt-in. The new window stays: it mends that opt-in path, and nothing here counts against it.
- **A possible next step, for the maintainer to decide, untested:** when a window's text ends on a single timestamp and the VAD's spans hold more than about 2 s of speech after it,
  go on from that timestamp instead of passing over the rest. It would catch the early stop with or without a pause. It is
  a new mechanism, so it would need its own registration and speech none of the four checks has used (test-other is left).

## Files

- `grade.txt`: the held-out check's `grade.py` on these files. Re-run on the committed copies, it is byte-identical.
- `clean-out.jsonl.gz`, `quiet-out.jsonl.gz`: every transcript, with tokens, windows and the VAD's spans. `clean.log`, `quiet.log`: progress.
- `clean.jsonl`, `quiet.jsonl`: the inputs, the audio's directory removed; their registered sha256 is computed without it and still matches.
- `early_stop.py`, `early_stop.txt`: clips whose last segment ends well before their speech does. Of the two listed, only
  `422-122949-0009` is an early stop; the other lost its start, and its timestamps are early.
