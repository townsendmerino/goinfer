# IS-C1: should the Silero VAD be on by default for Whisper transcriptions? (registration, 2026-12-17)

Registered before any run, as the maintainer asked on 2026-12-17. The answer feeds a default change, so the bars below are
fixed. They may be tightened, never loosened after data. The verdict is a recommendation: the default stays off until the
maintainer decides.

**Slice.** whisper-small, CPU, float32, greedy, on an Intel Core i5-8257U laptop running Linux. Build: origin/main at
e54123de4 plus this change's test, `internal/runtime/vad/default_real_test.go:TestVAD_defaultArms`, which adds no production
code. Results are whisper-small results, not Whisper in general. Not timed: no speed claim. Run under
`timing-lock run --shared`.

**Arms.** One binary, the same inputs. Both use the serve route's policy (`transcriptionPolicy` at temperature 0: fallback
temperatures, thresholds 2.4/−1/0.6, conditioned on the previous text, energy guard `SkipSilence`), task transcribe, language
detected. **off**, today's default: energy guard only. **on**: the energy guard after the VAD at its defaults (`vad.Params{}`,
the same as `chunking_strategy: "auto"`), through `TranscribeOptions.Speech`.

**(1) Clean set:** the 73 LibriSpeech dummy clips. Metric: WER with S14's normaliser (`norm` from
`docs/measurements/s14-whisper/s14f_grade.py`), and the count of clips whose text is byte-identical between arms.
**Bar:** WER(on) − WER(off) ≤ +0.10 points, and no clip loses its first or last reference word with VAD on when it keeps it
with VAD off. Any such clip is listed.

**(2) Quiet set:** 24 long clips built in the test with fixed seeds. For each of 3 gap lengths (30, 60, 120 s) and 4 fills
(zeros, or uniform white noise of amplitude 0.003, 0.01 or 0.03), cell k = rep·12 + length·4 + fill:
- rep 0: clip ids[2k], the gap, clip ids[2k+1] (ids sorted);
- rep 1: clip ids[2k] followed by the gap;
- noise seed 1000 + k; the reference text is the clips' transcripts joined.

Metric: invented words, meaning insertions in the alignment against the reference (`grade.py`, edit distance, ties broken
in the order diagonal, deletion, insertion). **Primary:** the number of clips with an insertion run of at least 3 words.
Also reported: total inserted words and lost reference words, per arm and per clip.

**Decision rule.**
- **RECOMMEND DEFAULT ON:** (1) passes, and (2)'s primary count with VAD on is at most half the count with VAD off, and no
  quiet clip is worse with VAD on. Worse means more inserted words or more lost reference words than VAD off (tightened from
  "worse" alone).
- **KEEP OFF:** (1) fails.
- **AMBIGUOUS → parked** otherwise, stating what would settle it. If (2) shows no hallucination under either arm (primary
  count 0 with VAD off), the verdict is AMBIGUOUS: no benefit shown.

**Stopping rule.** One run per arm. Outputs are deterministic (greedy, and the fallback temperatures draw from a seeded
stream). No re-run to move a verdict. A crash is fixed and the run repeated, and RESULTS.md lists it.

**Instruments.** `TestVAD_defaultArms` writes every transcript to one JSON file. `grade.py` reads that file and prints the
numbers and the verdict. Both are committed with this registration.
