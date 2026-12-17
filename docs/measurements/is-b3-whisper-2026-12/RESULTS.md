# IS-B3 results, read 2026-12-17

Graded against `REGISTRATION.md` (this directory, committed before any result was read). Correctness records, not
timings: the wall times below are what each run took on a box shared with other work, and are not speed claims.

Machine: a Linux PC with an RTX 2070 SUPER (8 GB, compute capability 7.5, driver 620.70.06) and 16 CPU threads. Every
checkpoint was read from `~/models` on the local NVMe. Reference: transformers 5.15.0, torch 2.12.0 on the CPU, float32,
eager attention (`whisper_clips_hf.py`). Grader: `docs/measurements/s14-whisper/s14f_grade.py`, unchanged.

## whisper-large-v3-turbo

**G-B3a, CPU: PASS.** goinfer's `Transcriber` on the CPU (`TestWhisperSmall_clips`, G-S14f3's goinfer arm, built at
`1e7eb2e20` with `GOINFER_WHISPER_DIR` set to this checkpoint) against the transformers arm:

```
73 clips, 1150 reference words
  transformers float32 WER 3.91%   goinfer float32 WER 3.91%
G-S14f3: byte-equal texts on 73/73 (bar >= 70.0); |WER diff| = 0.00 pts (bar <= 0.30): PASS
record: language detected differently on 0/73 clips
```

The CPU arm keeps texts and languages, not ids (it is G-S14f3's arm as it was); the ids are compared on the CUDA run
below. 2,221 s for the goinfer arm and 2,550 s for the transformers arm, the two running at once on a box at load 19 to 42.

**G-B3b, CUDA: PASS, at float32.** `TestWhisperCheckpoints_clipsOnDevice` (`backend/cuda`, tags `cuda goinfer_testhooks`)
at `f9544a910`, the encoder and the decoder attached to CUDA as serve attaches them; the package's device ledger released
both devices. The same verdict, texts and ids read at `ec39180f7` (111 s), before the test moved file and closed its encoder
device:

```
encoder on the device: weights resident; decoder: weights resident
whisper-large-v3-turbo on CUDA: byte-equal texts 73/73 (bar >= 70.0), |WER diff| 0.00 pts (transformers 3.91%, goinfer 3.91%;
bar <= 0.30), ids equal 73/73, language differs 0/73: PASS
--- PASS: TestWhisperCheckpoints_clipsOnDevice (137.18s)
```

The placement line carries no "f16": on this card (compute 7.5) `gemm_f16_tc80` does not load, so both halves ran their
float32 weights. **The float16 path on turbo is not exercised by this record.** It needs a device of compute 8.0 or
newer. Fit: the server's own load (`serve --model whisper-large-v3-turbo --backend cuda`) put both halves resident in
19.3 s; the card went from 556 MiB used (the desktop's context) to a peak of 4,416 MiB during the 73 clips, so the model
and its buffers held about 3.9 GB.

**Predictions.** G-B3a at 73/73 (0.7) and G-B3b at 72/73 or better (0.75) held.

## The CPU test itself, on whisper-small

`TestWhisperCheckpoints_clips/whisper-small` (at `ec39180f7`; its golden is G-S14f3's transformers arm, which kept texts
only) read the same verdict whisper-small has carried since G-S14f3, through the new test rather than the old arm:

```
whisper-small on the CPU: byte-equal texts 73/73 (bar >= 70.0), |WER diff| 0.00 pts (transformers 6.70%, goinfer 6.70%;
bar <= 0.30), ids equal 0/73, language differs 0/73: PASS
```

The "ids equal 0/73" was a reporting fault (a golden without ids counted against 73); the grade now counts ids only over
the clips whose reference kept them, and would print 0/0. It was run on whisper-small, the cheapest checkpoint, because
turbo's CPU arm had already passed through the same `Transcriber` path, and re-running an arm that has read is not done
here.

## A loader difference the gate could not see: distil-large-v3's configured language

distil-large-v3's `generation_config.json` sets `"language": "<|en|>"`, and transformers' `generate` uses it instead
of detecting a language when the caller names none. goinfer ignored the field and detected. On these English clips both
come to `<|en|>`, so the 73-clip gate cannot tell them apart. `TestGenerate_configLanguage` (red on all three spellings
before the change) holds the transformers behaviour in `promptFor`, which short-form and long-form share.

## whisper-large-v3

**G-B3a, CPU: PASS.** The same two arms; the goinfer arm's test binary was built at `3d07a40a7` (the configured-language
change, which does not touch a checkpoint whose config names no language, as large-v3's does not):

```
73 clips, 1150 reference words
  transformers float32 WER 4.00%   goinfer float32 WER 4.00%
G-S14f3: byte-equal texts on 73/73 (bar >= 70.0); |WER diff| = 0.00 pts (bar <= 0.30): PASS
record: language detected differently on 0/73 clips
```

2,846 s for the goinfer arm and 2,996 s for the transformers arm, again side by side on a loaded box. The prediction that
large-v3 was the likeliest to lose a clip (32 decoder layers) did not come true: it lost none. Not run on CUDA: the
device gate is scoped to turbo, so large-v3 on CUDA is unchecked (not measured either way, including whether it fits).

## distil-large-v3

**G-B3a, CPU: PASS.** The same two arms, the goinfer arm's binary built at `3d07a40a7`, so it took the checkpoint's
configured `<|en|>` as transformers' generate does (the change described above) rather than detecting:

```
73 clips, 1150 reference words
  transformers float32 WER 5.57%   goinfer float32 WER 5.57%
G-S14f3: byte-equal texts on 73/73 (bar >= 70.0); |WER diff| = 0.00 pts (bar <= 0.30): PASS
record: language detected differently on 0/73 clips
```

1,017 s for the goinfer arm and 698 s for the transformers arm. The prediction that distil-large-v3 was the likeliest to
need a loader change held, in the form found above: its generation_config's `language`, which the clips cannot see.

## Summary

| checkpoint | G-B3a, CPU | G-B3b, CUDA | WER, both sides |
|---|---|---|---|
| whisper-large-v3-turbo | PASS, 73/73 | PASS at float32, 73/73 texts and ids; float16 path not exercised (compute 7.5) | 3.91% |
| whisper-large-v3 | PASS, 73/73 | not in scope | 4.00% |
| distil-large-v3 | PASS, 73/73 | not in scope | 5.57% |

No bar was moved and no checkpoint failed a gate. Logs of every arm are kept on the measuring machine beside the goinfer
arms committed here (`go-<checkpoint>.json`); the transformers arms are the goldens under
`internal/runtime/whisper/whisperclips/testdata/`.
