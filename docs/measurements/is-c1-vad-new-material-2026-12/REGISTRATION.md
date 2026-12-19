# IS-C1: should the VAD be on by default? New material, two models (registration, 2026-12-19)

Registered before any transcript of this data. The maintainer asked for it on 2026-12-18, after the pass on read English (`docs/measurements/is-c1-vad-final-2026-12/RESULTS.md`), which covered one model and no
other language, meeting, music or real noise.

**Question.** With `chunking_strategy=auto` as it is now (#1938), is a request with no settings at least as well served with the VAD on as off, on both models?

**Slice.** whisper-small (f32) and whisper-large-v3-turbo (f16), greedy, encoder and decoder on CUDA: an RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux; checkpoints on local NVMe.
`backend/cuda/audio_tower_close_test.go:TestVAD_heldoutArms`, built at 59bf60603 with `-trimpath` and `CGO_ENABLED=0`, sha256 `d70c9804…e007`. **Arms:** off, today's default; on, `auto`'s settings. No language is named.

**Data,** all public and open, none used here before, 2.6 GB downloaded; `sums.txt` has every file's sha256.
`build_sets.py`: 1,165 inputs, 9.0 h, PCM sha256 `0d600164…7c7f`, manifest `19199ac6…9715`.
- **Other languages:** FLEURS test (CC BY 4.0): German, French and Japanese, 250 sentences each, and Hindi, 217. Read speech, one sentence a clip.
- **Other languages with a pause:** 24 pairs of other FLEURS sentences a language, 30, 60 or 120 s apart, the gap zeros or noise.
- **Meetings:** AMI (CC BY 4.0), one distant table microphone: ten minutes from minute 5 of 12 meetings, 20,295 words. Natural pauses, room noise, people talking over each other.
- **No speech:** 45 minutes of nine DEMAND rooms, streets and parks (its page says CC BY-SA 3.0, its record CC BY 4.0), leaving out the places recorded among talking people, and 45 GuitarSet takes (CC BY 4.0). Not checked by ear.

**Bars, the same for each model,** by `grade.py`. All compare on with off.

| | bar | if missed |
|---|---|---|
| wrong-language clips, FLEURS, 967 clips | on ≤ off + 5 (0.5%) | FAIL |
| other languages, error difference: mean of German, French and Japanese (characters) | ≤ +0.20 points | FAIL |
| its 95% interval, sentences drawn again within each language | upper end ≤ +0.50 | ambiguous |
| pauses, clips with ≥ 3 invented words in a row | on ≤ off / 2 | ambiguous |
| pauses, lost words, without Hindi | on ≤ off × 1.10 | ambiguous |
| meetings, word error difference | ≤ +0.50 points | FAIL |
| meetings, lost words | on ≤ off × 1.10 | ambiguous |
| meetings, inserted words | on ≤ off × 1.10 | ambiguous |
| no speech, clips with ≥ 3 words in a row | on ≤ off / 2 | ambiguous |

Two error bars are wider than the +0.10 and +0.20 on read English because these sets have fewer words and more errors, so the same clip moves them more. Hindi has no error bar: whisper-small is too weak on it. Its figures are reported.

- **PASS:** both models meet every bar. A pull request that turns the default on is written as a draft, with a way to turn it off per request and per server; the maintainer decides.
- **FAIL:** either model misses a FAIL bar. **AMBIGUOUS → parked:** anything else.
- **A split result is not a pass.** If one model passes and the other does not, the default stays off for both.

**Reported, not graded:** each language and meeting, time per arm, and the VAD's own cost, already measured on synthetic audio with `internal/runtime/vad/vad_test.go:BenchmarkVAD`: a 1-minute clip takes 0.08 s on a
Ryzen 9 5900XT and 0.13 s on a Core i5-8257U, a 30-minute one 2.3 s and 3.5 s. The server takes at most 10 minutes a request.

**Known before this.** The language is now detected from the same window in both arms, so the first bar can move only where that window holds under 1 s of speech. The second encoder pass costs time on short clips: in a smoke on 60 used clips
of 6 s, whisper-small took 21.0 s with the VAD and 15.5 s without, and turbo 23.6 s and 14.4 s. No bar covers time; the maintainer weighs it.

**Stopping rule.** One run of both models. No re-run to move the verdict, no bar and no VAD rule changed after data. A crash, or a device that declines, is fixed and the run repeated whole, and RESULTS.md lists it.

`run.sh`, under the timing lock held exclusively: about an hour.
