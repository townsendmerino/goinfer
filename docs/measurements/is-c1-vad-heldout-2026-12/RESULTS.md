# IS-C1: VAD on by default, checked on held-out speech (results, 2026-12-18)

Registered in `REGISTRATION.md` here (#1865), merged before the run. One run on 2026-12-18, 01:44–02:26 PT, with no crash, no
declined load and no re-run. Everything pinned matched its sha256. Machine: an RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux;
encoder and decoder on CUDA, greedy, whisper-small (`model.safetensors` sha256 `1d773488…596b`) read from local NVMe. The
desktop compositor held 117 MiB of the card. Not timed.

**These are whisper-small results.**

## Verdict: AMBIGUOUS → parked. The default stays off.

| | VAD off (today) | VAD on | bar | |
|---|---|---|---|---|
| clean difference, 2,620 clips, 52,576 words | 3.753% | 3.768% | ≤ +0.10 points | **+0.015: met** |
| clean interval, 95%, by speaker | | [-0.053, +0.079] | upper end ≤ +0.20 | met |
| clean edge words, clips losing a first or last word | 31 | 36 | on − off ≤ 0.5% of clips | **+0.19%: met** |
| quiet clips with ≥ 3 invented words in a row, of 192 | 38 | 0 | on ≤ off / 2 | met |
| quiet lost words, of 5,425 | 31 | 507 | on ≤ off × 1.10 | **NOT MET** |

Reported, not graded: 2,132 of the 2,620 clean texts are identical between the arms, no clean clip came out empty in either, and
inserted words on the quiet set fall from 2,114 to 12.

## Where the 507 lost words are

From the saved transcripts and VAD spans; `lost_words.txt` has the counts and every clip. This was not registered: it
explains the miss and does not change the verdict.

- **Whole utterances, in 25 clips.** 25 of the 96 clip-gap-clip inputs lose their second utterance: 24 lose all of it, one all but
  one word. Those 25 clips lose 478 words with the VAD on and 2 with it off. The other 167 clips lose 29 in each arm.
- **The joined shape only.** Clip-gap inputs lose 22 words with the VAD off and 15 with it on.
- **Gap length and fill do not explain it.** Drops by gap are 5, 11 and 9 of 32 (30, 60, 120 s), and by fill 3, 8, 6 and 8 of 24
  (zeros, then noise at 0.003, 0.01 and 0.03). With the VAD on every one of these gaps becomes the same second of zeros, so the
  gap's length does not reach Whisper, and its noise only in the 300 ms of padding. These counts are too small to rank the cells.
- **The VAD did not cut the speech out.** In all 25 clips its spans cover the second utterance, within about half a second of what
  it keeps of the same utterance alone. Alone, in the clean set with the VAD on, those 25 utterances lose 2 of their 478 words.
  Whisper was given the speech and did not write it.
- **Mostly not q07's merge.** In the first check, q07's one segment ran on across the second utterance. Only 4 of the 25 look like
  that: the last segment has the first utterance's words and an end time in or after the second. In the other 21 the last segment
  ends with the first utterance, and nothing follows.

**The likely mechanism** is in `internal/runtime/whisper/longform.go:retrieveSegments`. Every one of the 25 joined clips is 6 to
22 s long, so both utterances share one 30 s window. When the model ends its text on a single timestamp, the loop, as transformers' does,
takes the window as finished and moves past all of it, so speech after that point is never decoded. With the VAD off, the
long gap puts the second utterance in a later window, which is decoded for itself.

**What the saved data cannot show:**
- The raw tokens and the window records were not saved. That the 21 ended on a single timestamp is inferred from the code
  and the missing text, not read from the output.
- Why the model stopped in these 25 and not in the other 71. All but 2 of the 96 pairs join two different speakers, so a change
  of voice may matter; two same-speaker pairs cannot say. The second check had no such loss, with the same gap, on 12 joined
  clips, and all 12 were one speaker. The rate, 26%, is for this built shape, not for real recordings.
- Whether a longer gap would help. Only one gap was run.

Also seen: in 31 of the 71 joined clips that kept their words, one segment still runs across the join, so its times span the
whole cut pause.

## Suggested next step, for the maintainer to decide

**Start a new Whisper window after a long cut pause, instead of joining across it.** Short pauses would still be joined as now. It
aims at the cause above: no window would hold speech from both sides of a long pause, so neither an early stop nor a merged
segment could lose the far side. It costs about one more encoder pass for each long pause, and it is untested.

It would need its own registration, with the pause length fixed beforehand and utterances none of the three checks has used, since
test-clean has now been seen. That set should include same-speaker pairs, and the run should save the tokens and window records.

Until then the default stays off and `chunking_strategy` stays opt-in. A request that turns it on for audio with long pauses can
lose speech after a pause.

## Files

- `grade.txt`: the grader's output. Re-run on the saved transcripts, it is byte-identical.
- `clean-out.jsonl.gz`, `quiet-out.jsonl`: every transcript, with segments and the VAD's spans. `clean.log`, `quiet.log`: progress.
- `clean.jsonl`, `quiet.jsonl`: the inputs, with the audio's directory removed from each path. The sha256 in `REGISTRATION.md`
  is computed without it, so these files still match.
- `lost_words.py`, `lost_words.txt`: the breakdown above. Both scripts take `clean.jsonl`, the unzipped `clean-out.jsonl`,
  `quiet.jsonl` and `quiet-out.jsonl`, in that order.
