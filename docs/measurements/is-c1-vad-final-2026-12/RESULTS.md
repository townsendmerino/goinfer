# IS-C1: VAD that keeps the speech it found, on LibriSpeech dev-other (results, 2026-12-18)

**Verdict: PASS (`RECOMMEND DEFAULT ON`). All five bars are met.** It is a recommendation: the default stays off until the maintainer changes it. **The settings that passed are not yet
ones a request can ask for** (below), so turning it on is a code change, not a switch.

Registered in `REGISTRATION.md` here (#1924), merged at 18:48 PT, before the run. One run, 2026-12-18, 19:48–20:21 PT, no failed start. An RTX 2070 SUPER, 8 GB,
driver 620.70.06, Linux; whisper-small (`model.safetensors` sha256 `1d773488…596b`) from local NVMe, encoder and decoder on CUDA, greedy. **These are
whisper-small results on read speech.**

| | VAD off (today) | VAD on | bar | |
|---|---|---|---|---|
| clean difference, 2,435 clips, 42,208 words | 10.105% | 9.920% | ≤ +0.10 points | **−0.185: met** |
| clean interval, 95%, by speaker | | [−0.476, +0.036] | upper end ≤ +0.20 | met |
| clean edge words, clips losing a first or last word | 83 | 88 | on − off ≤ 0.5% of clips | +0.21%: met |
| quiet clips with ≥ 3 invented words in a row, of 384 | 60 | 2 | on ≤ off / 2 | met |
| quiet lost words, of 9,811 | 114 | 109 | on ≤ off × 1.10 | met |

The clean interval includes zero: this shows clean speech is no worse within the bars, not that it is better.

## What the bars do not show

| | wrong words, off / on | lost | inserted |
|---|---|---|---|
| clean | 3,376 / 3,341 | 491 / 461 | 398 / 385 |
| quiet | 809 / 779 | 114 / 109 | 2,833 / 78 |

- **The lost words did not turn into wrong ones here:** on the quiet set wrong words fall too.
- **The new rule hardly came into play.** With the VAD on, 11 quiet windows and 28 clean ones went past the first temperature, and only those can be ones it kept. How many were is not known, because the no-speech
  probability is not saved. One likely case, `f199`, came back as "The" for "left behind at the landing". So the pass does not show that this rule works; it shows the VAD as a whole, with it, meets the bars on this set.
- **A single clip can get much worse.** 180 clean clips have more errors with the VAD on and 184 fewer. Of the six that got the most worse, four came out in another language: the cut audio changed the language Whisper detected. It
  detects the wrong language with the VAD off too, for the same two speakers (1701, 3663). A request that names its language does not meet this.
- The early-stop rule fired in no clean clip and two quiet ones, where errors went from 6 to 7 and from 0 to 3.

## What passed is not what `chunking_strategy` does today

| | threshold | padding | silence that ends speech | silence kept between stretches |
|---|---|---|---|---|
| **this check** | 0.5 | 300 ms | 100 ms | up to 1 s |
| `auto` | 0.5 | 30 ms | 100 ms | none |
| `server_vad`, defaults | 0.5 | 300 ms | 200 ms | none |

The long-pause, early-stop and no-speech rules are the same in all three. A default turned on from this result has to use the first row.

## Beside the earlier checks

The verdict is for this set alone. Over the four checks the VAD arm changed three times, each time after a miss, and the first three were not passes. With the rules as they are now and the clean scores from saved transcripts,
test-clean and test-other meet all five bars and dev-clean misses two of the clean ones, by +0.108 points against 0.10 and +0.228 against 0.20 (`docs/measurements/is-c1-vad-keep-2026-12/USED-SETS.md`).

## Cost (exploratory)

| | windows decoded, off / on | transcription time, off / on |
|---|---|---|
| clean, 4.2 h | 2,445 / 2,446 | 723 s / 728 s |
| quiet, 384 clips | 1,120 / 580 | 322 s / 173 s |

The time leaves out the VAD itself, which runs on the CPU before it and was not timed.

## What this leaves

- **For the maintainer to decide:** whether to turn the VAD on by default, with the settings of the first row. Not covered by these checks: other Whisper sizes, speech that is not read aloud, music, and noise other than the synthetic kind used here.
- No unused dev or test set of LibriSpeech is left, so a later change to these rules cannot be checked on this corpus.

## Files

- `grade.txt`: the held-out check's `grade.py` on these files. Re-run on the committed copies, it is byte-identical.
- `clean-out.jsonl.gz`, `quiet-out.jsonl.gz`: every transcript, with tokens, windows and the VAD's spans. `clean.log`, `quiet.log`: progress.
- `clean.jsonl`, `quiet.jsonl`: the inputs, the audio's directory removed; their registered sha256 still matches.
- `detail.py`, `detail.txt`: the counts and clips above.
