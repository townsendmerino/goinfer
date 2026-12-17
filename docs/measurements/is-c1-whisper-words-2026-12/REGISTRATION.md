# IS-C1 PR 1: Whisper word timestamps, registered 2026-12-17 before any result is read

A correctness gate for a new capability, not a benchmark: no number here is a speed claim.

**Question.** Do goinfer's word timestamps (`TranscribeOptions.Words`: the checkpoint's alignment heads, per-frame
normalisation, median filter, DTW, word grouping and punctuation merging) give the words and times transformers gives:
`generate(return_timestamps=True, return_token_timestamps=True)` with the feature extractor's attention mask, then the ASR
pipeline's word collation (`_decode_asr` with `return_timestamps="word"`) over its tokens and token timestamps?

**Arms.** whisper-small (`~/models/whisper-small`, local NVMe), float32 on the CPU, greedy, language detected,
`task="transcribe"`. Reference: transformers 5.11.0, torch 2.16.0 CPU, eager attention, `words_ref.py` here. goinfer:
`Transcriber.TranscribeWith(samples, {Words: true})`. Clips: the 73 LibriSpeech clips of G-S14c4 (asset
`GOINFER_WHISPER_CLIPS`), each short form, plus one long-form composite: the clips in id order concatenated until the
total first reaches 60 s.

**Metric.** Per clip: whether the word texts are identical (same count, same strings, leading spaces and merged
punctuation included). Over the clips whose words are identical: each word's start and end against the reference's
(two boundaries a word), |difference| in seconds.

**G-C1w (short form).** PASS: words identical on at least 70 of 73 clips (G-S14f3's slack for a near-tie in generation,
which changes the tokens before any timing is read), **and** at least 95% of boundaries within 0.02 s (one timestamp
frame) on those clips. FAIL: fewer than 66 clips identical, or under 90% of boundaries within 0.02 s. Between the two:
ambiguous, parked; the PR is not armed and the maintainer is told.

**G-C1w-long.** The composite: words identical and at least 95% of boundaries within 0.02 s. Same FAIL and ambiguous
bands as G-C1w (one case: words not identical is FAIL).

**Recorded beside, not graded:** the fraction of boundaries exactly equal (to 0.01 s), the worst difference, and the clips
whose words differ with the first differing word.

**Amendment, 2026-12-17, before any gate result was read.** The reference first registered was the ASR pipeline called
end to end. A development check on one clip found that the pipeline's own generate call decodes that clip differently
from `model.generate` on the same features (" Apostle" against token 50244, " apostle"), which goinfer already matches
(G-S14g3). That arm would grade the decoding, not the word timing, so the reference is the pipeline's word collation run
over `model.generate`'s tokens and token timestamps. The bars are unchanged.

**Stopping rule.** One run of each. The tolerance and bars are not moved after a result is read. A FAIL is read for its
cause; a bug fix is a new run, and both runs are recorded in RESULTS.md.

**Outcomes.** PASS: the serve route accepts `timestamp_granularities[]=word`. FAIL: the alignment or grouping differs from
the reference; the route is not opened until it passes.

The unit tests (DTW, median filter, punctuation merging on hand-made matrices; a red-first route test that `word` is
accepted) are ordinary engineering and are not part of this registration.
