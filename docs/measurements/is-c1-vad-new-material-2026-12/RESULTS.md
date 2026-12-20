# IS-C1: should the VAD be on by default? New material, two models (results, 2026-12-19)

**Verdict: FAIL. The default stays off.** whisper-small missed the meeting bar: its word errors rise from 66.26% to 69.65%, +3.39 points against a bar of +0.50. large-v3-turbo missed one bar too, words lost in meetings, and is AMBIGUOUS by itself. Every other
bar is met on both models. `chunking_strategy` stays what it is, off unless a request asks for it.

Registered in `REGISTRATION.md` here (#1945), merged before either run. The graded run was 2026-12-19, 17:30–19:43 PT, about 2 h 12 min. An RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux; checkpoints on local NVMe; encoder and decoder on CUDA. The CPU
boost setting read 1 before and after. The load average was 18 as the run began, from work that had just ended.

**One stopped run, as the registration requires it listed:** the first start, 10:00–11:40 PT, hit the script's own limit of 100 minutes a model with whisper-small at 1,142 of 1,165 inputs. The rule for a crash was applied to it: fixed, and repeated whole. Only the time
limits changed (240 minutes a model, 5 hours in all). From the stopped run only its progress log and the times per set and arm were read. Its transcripts are kept apart, not graded and not read.

| | small, off → on | bar | | turbo, off → on | bar | |
|---|---|---|---|---|---|---|
| wrong-language clips, of 967 | 25 → 25 | 30 | met | 28 → 28 | 33 | met |
| other languages, mean error difference | −0.024 | +0.20 | met | +0.083 | +0.20 | met |
| its interval's upper end | +0.344 | +0.50 | met | +0.293 | +0.50 | met |
| pauses, clips with an invented run, of 96 | 24 → 9 | 12 | met | 27 → 1 | 13.5 | met |
| pauses, lost words, without Hindi | 116 → 108 | 127.6 | met | 270 → 117 | 297 | met |
| **meetings, word error difference** | **+3.390** | +0.50 | **NOT MET** | −9.089 | +0.50 | met |
| **meetings, lost words** | 6,111 → 6,161 | 6,722.1 | met | **5,676 → 6,408** | 6,243.6 | **NOT MET** |
| meetings, inserted words | 93 → 86 | 102.3 | met | 498 → 302 | 547.8 | met |
| no speech, clips with ≥ 3 words, of 90 | 13 → 2 | 6.5 | met | 57 → 0 | 28.5 | met |

## The meetings

Read from the transcripts after the verdict (`detail.txt`). This explains it and does not change it.

- **Neither arm transcribes these meetings well.** One microphone on the table, several people at once: whisper-small gets two words in three wrong, turbo about half.
- **whisper-small heard six of the twelve English meetings in another language,** five Welsh and one Dutch, in both arms, because both detect the language from the same audio. Those six are lost either way.
- **The miss is not only those six.** In the six it heard as English, errors rise from 3,413 to 3,775 of 9,667 words, +3.74 points. Most of it is one meeting, `EN2002b`, 984 to 1,245, where the VAD arm repeats "I'm going to try".
- **turbo falls into loops in both arms,** in different meetings: "Thank you." or "Right." for minutes with the VAD off, "Yeah." or "Uh." with it on. Its better mean hides that: two meetings got much worse (`IS1009b`, 503 errors to 1,238; `ES2014b`
  kept 329 written words of 1,455) and five much better. The interval is [−22.4, +4.7], so the −9.1 shows nothing.
- With twelve meetings, one loop moves a figure by points. whisper-small's interval, [+0.536, +6.275], is still all above the bar.

## What the VAD does well here

With no speech it stops nearly all invented text: turbo wrote something for every one of the 90 clips without it ("Thank you." above all) and for 4 with it. With long pauses in other languages it does the same, and loses no more words. Those are reasons to ask for it on such audio, as a request can.

## Time

| seconds, off → on | whisper-small | large-v3-turbo |
|---|---|---|
| one sentence, 967 clips, 3.3 h | 666 → 717 | 385 → 533 |
| two sentences and a pause, 96 clips, 2.5 h | 810 → 173 | 186 → 96 |
| meetings, 12 clips, 2.0 h | 1,283 → 1,317 | 166 → 209 |
| no speech, 90 clips, 1.1 h | 1,199 → 19 | 38 → 1 |
| all | 3,959 → 2,226 | 775 → 839 |

whisper-small's time goes to the fallback ladder: in meetings it decodes a window 2.3 times on average with the VAD off and 2.1 with it on, and with no speech 2.8 times. So ten minutes of meeting take it about 107 s without the VAD and 110 s with it, and a clip with no speech
about 13 s and 0.2 s. These leave out the VAD itself, 0.08 s of CPU for a one-minute clip and 2.3 s for thirty minutes (Ryzen 9 5900XT).

## What a later attempt would need

No further work is planned. For whoever takes it up:
- A fix for repeated text in long noisy speech, in both arms, before the VAD is asked to help there. Until then a meeting's figure depends on which windows happen to loop.
- A better language guess on distant speech than the first window's, or meetings tested with the language named.
- More than twelve meetings, so one loop does not decide, and a close microphone beside the distant one.
- New data: every set used so far, these included, is now used.

## Files

- `grade.txt`: `grade.py` on these files; on the committed copies it is byte-identical. `detail.py`, `detail.txt`: the figures above.
- `small-out.jsonl.gz`, `large-v3-turbo-out.jsonl.gz`: every transcript, with language, tokens, windows and spans. `small.log`, `large-v3-turbo.log`: progress. `provenance.txt`: versions.
- `new.jsonl`: the inputs and their references, the audio's directory removed; its registered sha256 matches. The texts are FLEURS' and AMI's, CC BY 4.0.
- `run.sh` is as registered; the graded run used it with `-test.timeout 240m` for `100m`, under `timeout 5h`.
