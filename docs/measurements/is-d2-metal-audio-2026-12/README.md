# Voxtral's real encoder and whisper-large-v3-turbo on Metal

<!-- citations-at: c5ea06b04 -->

**Read 2026-12-18: every check passes.** Voxtral's real encoder matches the CPU's at worst cosine 0.999999594, and turbo with
both halves on Metal gives the CPU's tokens on ten clips and on about 100 s of speech. The weights stayed on the device. Two earlier
tries did not fit and are below, with one thing they showed about the memory guard.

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

## Results, 15:33 to 15:40 PST

The desktop was idle, 9.8 to 11.8 GB reclaimable (`cmd/hostmem -reclaimable`) and 1.2 GB of swap already in use. Each test is its own process under the timing lock.
Voxtral's and whisper-small's ran at `10c377f22`'s tests, turbo's at `9b959de3e`. Logs: `raw/`.

| check | result |
|---|---|
| Voxtral's tower, worst position cosine on the 2, 6 and 29 s clips (bar 0.99999) | 0.999999594, 0.999999903, 0.999999993 |
| turbo, ten clips | the CPU's tokens and language on 10 of 10 |
| turbo, long form, 4 windows | the same 379 tokens and 24 segments' times |
| whisper-small, long form, 4 windows | the same 373 tokens and 22 segments' times |

**Memory.** "On the device" is the weights, and in brackets with the activations, caches and registers.

| | on the device | peak footprint of the test process |
|---|---|---|
| Voxtral's encoder | 2,540,195,840 (2,676,899,840) bytes | 7,927,733,424 bytes |
| turbo's encoder | 2,540,195,840 (2,676,899,840) bytes | 6,897,099,848 to 6,986,163,248 bytes, both halves |
| turbo's decoder | (791,370,344) bytes | |

The footprint includes the float32 CPU copy. **The weights stayed resident:** a Metal tower uploads all its weights once and has no
streamed mode; the pressure level read 1 (normal) before and after each passing run, with a one-second watch that never saw 2, and system swap-outs did not move (4,092,454
throughout).

Exploratory, one run each: a Voxtral window took 1.2 s on Metal and 8.5 s on the CPU; turbo's long-form clip 7.5 s and 43 s.

**Not checked:** Voxtral's transcribed text on Metal (the language model was not fetched), and `whisper-large-v3` and
`distil-large-v3` on Metal.

## The tries that did not fit

1. **15:13 PST, beside the desktop's applications.** Voxtral's check at `10c377f22`, with swap at 1,900 MB of 3,072. The
   pressure level went to 2 (warning) 5 s in, while the CPU copy was loading, and the run was stopped there at a peak footprint of
   2,849,295,864 bytes. Swap-outs did not move and the level was back at 1 at once.
2. **15:34 PST, turbo, desktop idle** (`raw/first-try/`). The encoder went to Metal and the memory guard declined the decoder: it needs
   0.74 GiB, over a budget of 0.02 and 0.23 GiB on the two halves of the clips. The long-form run was declined the same way
   at -0.05 GiB and reached pressure level 2. The process was at a 9.2 GB peak footprint, partly the CPU pass's garbage.
   The tests now return that to the system before attaching Metal (`attachMetal`), which is what the passing runs did. No guard
   or threshold changed.

**What the second try showed about the guard, not changed here.** `backend/metal/register.go:towerBudget` is the memory
ceiling less what the process already holds on the GPU. When the ceiling is the live available memory
(`metalMemoryCeiling`), that reading has already fallen by the same bytes, so a first tower is counted twice. From the code: with the encoder's
2.49 GiB held, a budget of 0.02 GiB means about 2.5 GiB was available, and the decoder needed 0.74. The error is in the safe direction, but a Mac
with a few GB free can keep turbo's decoder on the CPU when it would fit.
