# IS-P53: Whisper turbo in float16 on a compute 7.5 card (registration, 2026-12-18)

Registered before any transcript was read in float16 on this card. The maintainer approved the change on 2026-12-18 on the condition that word errors
rise by at most 0.25 points.

**Why it stopped at compute 8.0.** The kernels use `mma.sync.m16n8k16` on f16 operands and the paired `cvt.f16x2.f32`, and the assembler refuses both below sm_80. It was a
missing instruction, not a gate: one m16n8k16 is two of sm_75's m16n8k8, which is what `gemm_f16_tc80_sm75.ptx` uses. The compute_80 module is unchanged.

**What takes it.** A Whisper checkpoint whose weights f16 holds exactly. The encoder and the decoder each decide by the same check and the same load, so on this card both
halves of large-v3-turbo move together. A one-row decode step gives the same bits as before; the cross keys and values and a prompt of 16 rows or more run on the tensor cores.

**Arms,** on the same clips, one build, in one process ([`harness.patch`](harness.patch), not merged): **f32**, both halves in float32, today's path; **enc**, the encoder in f16 and the decoder in
float32; **f16**, both in f16, which is what would ship.

**Policy:** the server's for a request at temperature 0 (greedy, with its fallback ladder and its conditioning), English given.

**Data** ([`build_sets.py`](build_sets.py)); manifest sha256 `ae69d419…2dec`, new PCM sha256 `f97202ab…d40d`:
- **known:** the 73 LibriSpeech clips every Whisper gate here has used, 1,150 words, so 0.25 points is 2 words.
- **fresh:** LibriSpeech dev-other (OpenSLR 12, CC BY 4.0, 314 MB), md5 `c8d0bcc9…7931`, the one OpenSLR publishes: the first ten utterances of each of its
  33 speakers, 330 clips, 7,093 words, 44 minutes, so 0.25 points is 17 words. No run here has used any of this
  set, and it was the last unused one; the utterances left out stay unused, but for the long inputs.
- **long:** six speakers, later utterances of each joined with 0.5 s of silence to at least 100 s, so each takes several windows: 1,647 words.
- **stress:** zeros, one-bit noise, speech at 4 times its level, speech clipped to a square wave, and full-scale noise and a full-scale square wave of 30 s. The energy guard is off for these, so
  the silent ones reach the encoder.

**Rule** ([`grade.py`](grade.py)), for **f16** and for **enc**, each against **f32**:

| | bar |
|---|---|
| known | word errors at most 0.25 points higher |
| fresh | word errors at most 0.25 points higher |
| every input | no NaN and no infinity in any encoder output or logit |

- **PASS:** all three are met.
- **FAIL:** any is missed, or an input has no transcript.
- **AMBIGUOUS, left as a draft for the maintainer:** the bars are met, but the one-sided 95% upper bound of the difference on **fresh** is over 0.25 points (10,000 resamples of the clips), or the
  **long** inputs are more than 0.25 points worse.

**Reported, not graded:** every text that differs; the worst encoder cosine by position, f16 against float32, with the 100th worst of a window's 1,500 and the median, and on the known clips how far the float32
encoder moves itself when its input changes by f16's rounding step; the largest activation among those f16 rounds (its limit is 65,504), on the first window of the long and stress inputs; windows that fell back.

**Speed and memory, exploratory.** In process, 15 known clips, ten pairs of f32 and enc and ten of f32 and f16, A B B A. Served, [IS-P50's `served_ab.py`](../is-p50-whisper-cuda-2026-12/served_ab.py): ten pairs against
`main`, with device and host memory. No peer is run.

**Form.** Tier: day; testing tier 2, because neither a fixture nor a small model can say what f16 does to turbo's words. Fit: both precisions are loaded at once, about 5 of 8 GB; a load that does not
fit fails the run. The transcripts are not timed, so no load average voids them; a timed pass that starts above a load of 8 is void and run again. Cost: about 20 minutes for the transcripts, under
the shared lock, then 5 and 12 for the two speed runs, each its own exclusive hold. Build: `9c076f5a2` with the harness, sha256 `e147b419…896e`.

**Stopping rule.** One run, no bar changed after it. A crash or a load that does not fit is fixed, the whole run repeated, and the record says so.

**Expected:** PASS at 0.85. The known clips should differ in 0 to 3 texts; the likeliest trouble is a fallback that only one arm takes on a hard fresh clip.

**Seen before this:** the kernel tests on this card, and the tiny fixture's encoder in f16 against float32 (100th worst position 0.99999288). `run.sh smoke`: three known clips, zeros and full-scale noise, whose texts are
equal in all three arms, with the largest activation 22.
