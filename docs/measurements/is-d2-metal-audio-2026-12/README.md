# Voxtral's real encoder and whisper-large-v3-turbo on Metal

**Status, 2026-12-18: not read yet.** The first try, by day beside the desktop's applications, was stopped by memory
pressure before it compared anything. The runs are left for the night.

Correctness checks, not timings. Machine: an Apple M1 Pro, 16 GB. #1877 and #1879 put the Whisper-style encoder and
Whisper's decoder on Metal and checked whisper-small; Voxtral's real encoder and any larger Whisper were named there as not
checked.

## Gates

The ones #1877 and #1879 used, with no bar moved.

| check | test | bar |
|---|---|---|
| Voxtral Mini's audio tower on Metal against the CPU tower, three LibriSpeech clips (2, 6 and 29 s) | `TestVoxtral_encoderOnMetal` | every position at cosine 0.99999 or more |
| turbo, both halves on Metal against both on the CPU, ten clips | `TestWhisperTurbo_tokensOnMetal` | the same tokens and language on all ten |
| turbo, about 100 s of joined clips with timestamps, the same two arms | `TestWhisperTurbo_longFormOnMetal` | the same tokens and segment times |
| whisper-small, long form again, because its reference arm now has the encoder on the CPU too | `TestWhisperSmall_longFormOnMetal` | the same tokens and segment times |

A test that does not fit is not a failure and not a pass: `run.sh` stops it at memory pressure, or the tower's own memory guard
declines, and the check stays unread.

## Files

- `whisper-large-v3-turbo` at `41f01f3f`, from Hugging Face. `model.safetensors` is 1,617,824,864 bytes, sha256
  `542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1`, equal to the published one.
- Voxtral Mini 3B 2507 at `3060fe34`: `voxtral_tower_fetch.py` reads only the audio tower and the projector by HTTP ranges, 489
  tensors and 1,328,109,568 bytes of data. The written `model.safetensors` is 1,328,169,992 bytes, sha256
  `d575cf38599849891e6ae7255229a8eee9a0f762621477d7bd6395e351efcbb0`. Ranges cannot be checked against the published
  sha256 of the whole shards, and were not. The projector is not used by the check: it runs on the CPU.
- The 73 LibriSpeech clips (`GOINFER_WHISPER_CLIPS` in `testdata/assets.json`).

## The day run, 2026-12-18 15:13 PST

`TestVoxtral_encoderOnMetal` at `10c377f22`, with swap already at 1,900 MB of 3,072 and the pressure level at 1 (normal).
The level went to 2 (warning) 5 s in, while the CPU copy was still loading, and the run was stopped there. Its peak footprint was
2,849,295,864 bytes. Swap-outs did not move (3,951,412 before and after), and the level was back at 1 at once. The tower's
memory guard was never asked: it runs after the CPU copy is loaded. No turbo run was started, because turbo needs more.

Computed from the tensor sizes, not measured: both copies of a checkpoint sit in the same memory, as float32. Voxtral's
tower is 2.55 GB on the CPU side and 2.68 GB on the device with its activations, about 5.5 GB in all. Turbo is 3.24 GB and
about 3.5 GB, about 7 GB in all. The machine had 6.6 GB reclaimable (`cmd/hostmem -reclaimable`) after the run was stopped.
