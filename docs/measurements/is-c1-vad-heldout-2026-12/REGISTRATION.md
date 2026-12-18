# IS-C1: VAD on by default, checked on held-out speech (registration, 2026-12-17)

Registered before any run on this data. The maintainer asked for it on 2026-12-17, after the second check was AMBIGUOUS
(`docs/measurements/is-c1-vad-pad-2026-12/RESULTS.md`): its 73 clips were too few to settle a bar of 0.10 points, and had been
seen before. The verdict is a recommendation. The default stays off until the maintainer decides, whatever it says.

**Slice.** whisper-small, greedy, with the encoder and the decoder on CUDA: an RTX 2070 SUPER, 8 GB, driver 620.70.06, Linux. One
binary, `backend/cuda/internal/towers/vad_heldout_real_test.go:TestVAD_heldoutArms`, built at BUILDSHA and pinned by sha256
with its kernels. It fails if the device declines; nothing is transcribed on the CPU. Not timed. These are whisper-small results.

**Arms,** run one after the other on each input. Both use the serve route's policy, language detected.
- **off:** today's default, the energy guard only.
- **on:** exactly the second check's VAD arm: 300 ms of padding, and 1000 ms of zeros between spans or the length of the cut
  pause if that is shorter. Nothing was tuned again.

**Data.** LibriSpeech test-clean (OpenSLR 12, CC BY 4.0), which neither check has seen: 2,620 utterances, 40 speakers,
52,576 words. `build_sets.py` checks that no speaker, utterance or text is among the earlier 73 clips, which come from
dev-clean. The archive's md5 is the one OpenSLR publishes; the audio is not committed. sha256 as `build_sets.py` prints it:
PCM `1a158d6d…be8`, clean `3824749b…fbc5`, quiet `f3b7255e…ff0a`.
- **Clean:** every utterance.
- **Quiet:** 192 clips from 288 of those utterances, drawn once each (seed 20261217). 8 repeats of 2 shapes (clip, gap, clip;
  or clip, gap) × 3 gaps (30, 60, 120 s) × 4 fills (zeros; white noise at 0.003, 0.01, 0.03), noise seed 50000 + k.

**The rule is new, set before any of this data was run.** The first two checks allowed no clip to get worse and no edge word
to be lost. Over thousands of clips some will differ by chance, so those bars could not be met by any change and would say
nothing. They become rates. `grade.py`, with the same normaliser and alignment as before, decides:

| | bar |
|---|---|
| clean difference | WER(on) − WER(off) ≤ +0.10 points |
| clean interval | upper end of its 95% interval ≤ +0.20 points (paired bootstrap over the 40 speakers, 10,000 draws, seed 20261217) |
| clean edge words | clips losing a first or last reference word: on − off ≤ 0.5% of clips |
| quiet invented runs | clips with ≥ 3 invented words in a row: on ≤ half of off, and off has at least one |
| quiet lost words | reference words lost: on ≤ off × 1.10 |

- **RECOMMEND DEFAULT ON:** all five are met.
- **KEEP OFF:** the clean difference or the clean edge words bar is missed.
- **AMBIGUOUS → parked:** anything else.

Also reported, not graded: the WERs, identical texts, clips with no text, inserted words, and invented runs by gap and fill.

**Stopping rule.** One run. No re-run to move the verdict, and no bar changed after data. A crash, or a device that declines
the load, is fixed and the run repeated whole, and RESULTS.md lists it.

**Smoke test, done before this was registered, on the first checks' clips only:** 20 clean and 4 quiet inputs. Encoder and
decoder were both on CUDA, and all 48 texts equal the second check's CPU arms. At its speed the run takes about 50 minutes.

`run.sh heldout` is the night job. It writes every transcript and `grade.txt`.
