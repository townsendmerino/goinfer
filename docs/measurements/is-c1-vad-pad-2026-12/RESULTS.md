# IS-C1: VAD on by default, with 300 ms of padding and silence between spans? (results, 2026-12-17)

Registered in `REGISTRATION.md` here (#1862), merged before the run, as was the code for the gap (#1863). One run per arm on
2026-12-17, 16:40–16:59 PT, with no crash and no re-run. Build: origin/main at f64ad2d62. Machine: an Intel Core i5-8257U
laptop running Linux (amd64), CPU, float32, greedy, whisper-small read from local NVMe. Files here: `arms.json` (every
transcript, and the VAD's spans), `grade.txt` (the grader's output), `run.log`.

**These are whisper-small results, on inputs the first check had already shown.**

## Verdict: AMBIGUOUS → parked. The default stays off.

| | VAD off (today) | VAD on, 300 ms + gap | bar | |
|---|---|---|---|---|
| (1) WER, 73 clips, 1150 words | 6.52% | 6.61% | difference ≤ +0.10 pts | **+0.09: PASS** |
| (1) first or last reference word lost with VAD on only | | 0 clips | none | **PASS** |
| (1) texts byte-identical between arms | | 49/73 | reported | |
| (2) quiet clips with an insertion run ≥ 3 | 3 | 0 | on ≤ off / 2 | met |
| (2) quiet clips worse with VAD on | | 1 (q07) | none | **not met** |
| (2) inserted words, 24 clips | 75 | 2 | reported | |
| (2) lost reference words | 4 | 4 | reported | |

(1) passes and (2) does not, which the registration calls AMBIGUOUS.

## What the numbers show

- **The clip that decides it is q07, by one word.** The rule counts a clip as worse if it has more inserted words or more lost
  ones. With the VAD on, q07 has none of the three words invented without it, but one more lost: "a cooing dove" comes out as
  "accuing dove", two words merged into one. Its total errors fall from 6 to 2. The rule was fixed before the run, so the
  clip counts as worse and the verdict stands.
- **The clean set passes by the smallest margin it could.** The difference is one word error, 76 against 75. One more would
  have been +0.17 points, a FAIL. A set of 1150 words cannot resolve a bar of 0.10 points any better than that.
- **The failures of the first check are gone.** There, WER rose 0.70 points, two clips lost their first word, and q07 lost a
  whole 27-word utterance. Here no clip loses an edge word, and q07 keeps both utterances. Padding and gap changed together,
  so this run does not say which of them did it.
- **The hallucinations are still gone.** No quiet clip has an invented run, and inserted words fall from 75 to 2. Those two,
  in q10 and q13, are in the off arm too.
- **The off arm is the first check's, exactly:** all 73 clean and 24 quiet clips have the same text and segments. The code
  changes since then did not reach it.

## What would settle it

A new registration on speech neither check has seen, with a clean set large enough to resolve 0.10 points: tens of thousands
of words, such as a fixed slice of LibriSpeech test-clean. The per-clip rule for the quiet set would need deciding before
that run: whether one merged word makes a clip worse when its total errors fall. It should not be changed for this one.

Until then, `chunking_strategy` stays opt-in. A request can already ask for the padding
(`{"type": "server_vad", "prefix_padding_ms": 300}`, which also ends speech at 200 ms of silence, not the 100 ms used here).
The gap is `TranscribeOptions.SpeechGap`, which serve does not set.
