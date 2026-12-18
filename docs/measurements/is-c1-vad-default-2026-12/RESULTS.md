# IS-C1: should the Silero VAD be on by default for Whisper transcriptions? (results, 2026-12-17)

Registered in `REGISTRATION.md` here (#1859, committed and merged before the run). One run per arm on 2026-12-17,
13:48–14:34 PT. No crash and no re-run. Build: origin/main at e54123de4 merged with the registration's own
branch (ae87aeed6). Between those two commits nothing under `internal/runtime/whisper`, `internal/runtime/vad`, `multimodal`
or `internal/audio` changed. Machine: an Intel Core i5-8257U laptop running Linux (amd64), CPU, float32, whisper-small read
from local NVMe. Files here:
- `arms.json`: every transcript, both arms;
- `grade.txt`: `grade.py`'s output;
- `run.log`: the test's progress.

**These are whisper-small results.**

## Verdict: KEEP OFF, because (1) fails

| | VAD off (today) | VAD on | bar | |
|---|---|---|---|---|
| (1) WER, 73 clips, 1150 words | 6.52% | 7.22% | difference ≤ +0.10 pts | **+0.70: FAIL** |
| (1) texts byte-identical between arms | | 27/73 | reported | |
| (1) first or last reference word lost with VAD on only | | 2 clips (1272-135031-0020, 1272-141231-0023) | none | **FAIL** |
| (2) quiet clips with an insertion run ≥ 3 | 3 | 0 | on ≤ off / 2 | met |
| (2) inserted words, 24 clips | 75 | 0 | reported | |
| (2) lost reference words | 4 | 33 | reported | |
| (2) quiet clips worse with VAD on | | 3 (q02, q07, q11) | none | **not met** |

Either failure alone would keep the default off. The quiet set's own condition also fails, so the verdict would not change
even if the clean set had passed.

## What the numbers show

- **The VAD removes the hallucinations, completely, on this set.** Without it, whisper-small repeats the last sentence in
  every 30 s window of loud quiet. On q22 and q23 (120 s of noise at 0.01 and 0.03 after one short clip) it writes the
  sentence four more times, at 30, 60, 90 and 120 s. q07 repeats "by Harry Quilter MA." at 30 s. With the VAD there are no
  inserted words in any of the 24 clips.
- **On clean speech it changes the text of most clips.** 46 of 73 clips differ, mostly in punctuation and capitals
  ("He laments" becomes "he laments", commas come and go), plus some words, both better and worse. Net WER is +0.70
  points. The VAD trims each clip to its speech plus 30 ms of padding, so Whisper sees audio that begins almost at the
  first word. Two clips lose their first word: "I don't believe" becomes "Don't believe", and "The strength" becomes
  "strength".
- **Joining spans can lose speech.** On q07 the VAD finds both utterances, and the joined audio puts them about 60 ms
  apart. Whisper writes one segment, "by Harry Quilter MA.", from 0.32 s to 72.59 s, and the second utterance (27 words)
  is gone. q02 and q11 each lose one or two words at a join.

## What would change the answer (not run: this registration allows no second run)

The losses come from how little audio the VAD keeps around and between spans: 30 ms of padding at Silero's defaults, and
spans laid end to end. A new registration could test the same two sets with a larger pad, such as OpenAI's server_vad
default of 300 ms, which `chunking_strategy: {"type": "server_vad"}` already gives, and with a short silence between joined
spans. The quiet set says the benefit is real. The clean set says the opt-in should stay an opt-in until that is shown.
