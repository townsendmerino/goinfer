# Qwen3-ASR on CUDA against llama.cpp, re-measured: registered 2026-12-18 before the run

**Question.** How fast is goinfer's Qwen3-ASR 0.6B on an RTX 2070 SUPER against llama.cpp, now that its encoder and decoder run on the GPU?
The published row ([IS-B6](../is-b6-audio-peers-2026-12/RESULTS.md), build `1e7eb2e20`: 2.44 and 2.42 audio seconds a second against 31.91 and 31.86,
r 0.076) ran wholly on the CPU. PR #1847 moved the encoder's layers to the GPU and PR #1891 the prefill and decode.

**What is reused unchanged** from [IS-B6's registration](../is-b6-audio-peers-2026-12/REGISTRATION.md) and
[harness](../is-b6-audio-peers-2026-12/README.md): the 73 clips and their order, the checkpoint and llama.cpp's conversion of it, the llama.cpp build
(v1.2.0, `7b923e60a`), the requests, the metric (served real-time factor, RTF, and WER), the warm-up, the void rule, the grader and its bands. `asrm.py` imports
`audio_peers.py` and `grade.py`; it adds the two ungraded arms and reads where each pass ran from its server log. Immich is paused for the run.

## The build

The `serve-cuda` binary built from the head of `main` just before the run, at or after the commit that merges this page. That contains PR #1891. One binary
serves every goinfer pass; the results name its commit and say whether two changes that may merge first are in it: IS-P50's second fix (Whisper's
log-mel on every core), and a change of Qwen3-ASR's default head on CUDA from int4 to int8.

**The graded arm is that commit's default head, whichever it is.** The preflight reads it from the server's `head table:` line, the other head becomes
the ungraded arm, and the published row names the head.

## The arms, in order, in one session under the exclusive timing lock

| | arm | flags | passes | graded |
|---|---|---|---|---|
| 1 | Qwen3-ASR: goinfer, llama.cpp, llama.cpp, goinfer | as IS-B6: `--backend cuda --ctx 4096`, defaults otherwise (int4 weights, the default head); llama.cpp `-c 4096 --parallel 1` | 4 | **yes** |
| 2 | Qwen3-ASR, goinfer, the other head | arm 1's and `--embed-int4=false` (or `=true` if int8 is the default) | 2 | no |
| 3 | Voxtral Mini 3B, goinfer | `--backend cuda --ctx 4096` | 1 | no |

A preflight loads each goinfer arm once and sends one clip. It is the fit check, and it writes any weight bundle a first load has to.

## Rules

- **Band** (IS-B6's): r = goinfer RTF ÷ llama.cpp RTF, the median of the two pairs. **AHEAD** r ≥ 1.03, **BEHIND** r ≤ 0.97, otherwise
  **AMBIGUOUS**; also AMBIGUOUS if an engine's two passes differ by more than 5%. A WER difference over 1.0 point is called out as an
  accuracy difference.
- **Where it ran.** A goinfer pass counts as a GPU reading only if its log says the encoder loaded on `cuda`, no encoder declined, and all 74
  requests (the warm-up and 73 clips) decoded "on the resident path (prefill resident)". If either graded goinfer pass fails that, the cell is
  published as what it was (for example "encoder on the CPU"), not as a CUDA cell, and it is not re-run with other flags.
- **Void** (IS-B6's): a 1-minute load over 8.0, `MemAvailable` under the fit need plus 2 GB, over 2.0 cores of outside load, or the swap guard
  halting the server. A void pass runs once more after its group; both are listed and it is never averaged.
- **Stopping rule.** One session of the passes above, no re-run to move a band. A crash or an error is recorded as such. If the session is lost to
  the harness or the box before any graded pass is read, it may be started again, and the lost one is listed.
- **The other-head arm answers one thing:** whether IS-P49's exploratory gap (63 word errors with the int4 head and 51 with an int8 one, both decoding on
  CUDA; 54 with the decoder on the CPU; one pass each) shows again on this build. It is reported as word errors beside the graded arm's, with no
  verdict. It can't replace the graded row or change a default: that takes its own registration, on more audio than 73 clips.
- **Voxtral is an absolute speed,** one pass, no peer: llama.cpp refuses its audio at default settings (IS-B6).

## What each outcome means

The graded row enters `docs/benchmarks.md` beside the old one, whatever its band; the old row stays, marked as the older build. BEHIND or AMBIGUOUS opens no
new item (the encoder's and the head's are already open). No default and no guard changes.

## Cost and tier

- **Tier:** day; testing tier 2, because the number is published and only a served run against the peer gives it.
- **Instrument:** IS-B6's served harness. **Stopping rule:** above.
- **Expected wall time:** about 20 minutes: preflight 2; the graded cell 6 (two passes near 60 s, two near 15 s, loads and settling); the other head 4; Voxtral 4; slack for
  settling. Budget 60. The estimates are from IS-B6's and IS-P49's logs.

## Known before the run

IS-P49's exploratory passes at these flags took 58.8 s for the 481 s of audio (RTF 8.2, one pass, build `2128d03d2`) and 145.8 s for Voxtral (RTF 3.3, at
the default context). So the expected reading is r near 0.26, BEHIND. `asrm.py`'s log reader was checked on IS-P49's logs: it accepts the passes that ran on the
GPU and rejects the one whose encoder fell back to the CPU.
