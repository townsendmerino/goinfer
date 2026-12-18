# IS-C1: VAD on by default, with 300 ms of padding and silence between spans? (registration, 2026-12-17)

Registered before any run. The maintainer approved this follow-up on 2026-12-17, after the first check said KEEP OFF
(`docs/measurements/is-c1-vad-default-2026-12/RESULTS.md`). The bars may be tightened, never loosened after data. The verdict
is a recommendation: the default stays off until the maintainer decides.

**Slice.** whisper-small, CPU, float32, greedy, on an Intel Core i5-8257U laptop running Linux. Results are whisper-small
results, not Whisper in general. Not timed. Run under `timing-lock run --shared`. Build: origin/main once the code for the
gap has merged; RESULTS.md names the commit.

**Arms.** One binary, the same inputs, the serve route's policy as in the first registration (language detected).
- **off**, today's default: energy guard only. **It is re-run, not reused** from the first check's `arms.json`:
  `internal/runtime/whisper/device.go` and `multimodal/tower_support.go` have changed since e54123de4, and the gap changes
  `internal/runtime/whisper` too. None of this should reach the off arm, so RESULTS.md also reports how many of its texts
  equal the first check's. The new arm is graded against the new off arm whatever that count is.
- **on**: the energy guard after the VAD, with two changes from the first check. Padding is **300 ms** on each side of a span
  (OpenAI's `prefix_padding_ms` default). The joined audio has **1000 ms of zeros** between two spans, or the length of the
  pause that was cut if that is shorter. Everything else stays at Silero's defaults (threshold 0.5, minimum speech 250 ms,
  minimum silence 100 ms).

**Why 1000 ms, and the cap.** The request was at least 500 ms. With the padding, 1000 ms puts 1.6 s between two stretches of
speech: longer than a pause inside a sentence, so the spans read as separate, and far shorter than a 30 s window, so no
window is made only of inserted silence. The value comes from that argument; no other value was tried. The cap means a join
never has a longer pause than the clip had. Spans whose padding meets are continuous audio, and zeros there would cut into
a sentence.

**Sets, seeds, grader: the first check's, unchanged.** The 73 LibriSpeech dummy clips, the 24 quiet clips (noise seed
1000 + k), `TestVAD_defaultArms` with `-vaddefault.pad=300 -vaddefault.gap=1000`, and
`docs/measurements/is-c1-vad-default-2026-12/grade.py` as committed. Both sets were seen in the first check, and the padding
and gap were chosen because of what it showed. A pass is therefore evidence on these inputs, not on held-out ones.

**Bars and decision rule: the first check's, unchanged.**
- (1) Clean: WER(on) − WER(off) ≤ +0.10 points, and no clip loses its first or last reference word only with VAD on.
- (2) Quiet: clips with an insertion run of at least 3 words, on ≤ half of off; and no clip worse with VAD on (more inserted
  or more lost words).
- **RECOMMEND DEFAULT ON:** (1) and (2) both pass. **KEEP OFF:** (1) fails. **AMBIGUOUS → parked** otherwise, stating what
  would settle it, including when no off clip hallucinates.

**Stopping rule.** One run per arm. No re-run to move the verdict, and no second padding or gap value. A crash is fixed and
the run repeated, and RESULTS.md lists it.
