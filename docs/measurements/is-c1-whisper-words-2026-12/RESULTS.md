# IS-C1 PR 1: Whisper word timestamps, results (2026-12-17)

Registered in `REGISTRATION.md` (committed, and amended once, before any gate result). Machine: an Intel Core i5-8257U
laptop running Linux (amd64, 8 threads), CPU only, float32. whisper-small from local NVMe. Reference: `words_ref.py`,
transformers 5.11.0, torch 2.16.0+cpu. goinfer: `TestWhisperSmall_words`, golden `internal/runtime/whisper/whisperclips/testdata/words/whisper-small.json`.

## Run 1, against the reference as registered

| gate | words identical | boundaries within 0.02 s | exactly equal | worst | verdict |
|---|---|---|---|---|---|
| G-C1w (73 clips) | 73/73 | 2290/2304 = 99.39% | 2290 | 26.44 s | PASS |
| G-C1w-long (62.5 s composite) | yes | 154/304 = 50.66% | 154 | 59.48 s | **FAIL** |

**Cause of the misses: a bug in the reference, not in goinfer.** Every one of the 82 words outside the tolerance, on the
composite and on the one short clip with a second window (1272-128104-0004, 29 s, whose first window ends at 26.44 s), is
off by exactly the start of the 30 s window it was decoded in: 26.44 s, 29.98 s and 59.46 s. One boundary is off by
59.46 s + 0.02 s, the first word of a window, whose start is the time of the token before it. The cause is in
transformers 5.11.0's `generation_whisper.py`. `_retrieve_segment` adds the window's start to each segment's
`token_timestamps`, but `_pad_to_max_length` builds the returned `token_timestamps` from `result["token_timestamps"]`, the
window's own times without its start. So after the first window, every word the pipeline's collation reads restarts at 0.
goinfer adds the window's start.

## Amendment after run 1 (post hoc, labelled as such)

The reference was changed after run 1's result was read, so this is a post-hoc amendment. It is kept apart from run 1,
which stays in the record as a FAIL. The change is the smallest that removes the bug. The reference joins the segments'
own `token_timestamps` (transformers' offset copies) instead of the returned array. On a single window the two are the
same, so the short-form reference cannot move except on clip 0004's second window. The bars do not change. Commit:
"IS-C1: G-C1w reference joins the segments' offset token timestamps".

## Run 2, against the amended reference

| gate | words identical | boundaries within 0.02 s | exactly equal | worst | verdict |
|---|---|---|---|---|---|
| G-C1w (73 clips) | 73/73 | 2304/2304 = 100% | 2304 | 0.000 s | **PASS** |
| G-C1w-long (62.5 s composite) | yes | 304/304 = 100% | 303 | 0.020 s | **PASS** |

goinfer's code did not change between the runs; only the reference did. The one boundary that is not exact is the start
of the first word in the composite's third window (0.02 s, one timestamp step).

**Cost.** Words take one more decoder pass a window, teacher-forced on the CPU over the window's tokens, running the layers
up to the deepest alignment head (layer 10 of 12 for whisper-small). The extra memory is one layer's cross keys and
values (2 x 1500 x 768 float32, 9.2 MB for whisper-small), those tokens' self-attention, and the alignment heads' weights
(10 heads x at most 448 rows x 1500 frames float32, 27 MB at most). Nothing is collected when words are not asked for.
