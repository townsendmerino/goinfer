# Whisper and Qwen3-ASR against their peers again, after the speed work: registered 2026-12-18 before the run

**Question.** How fast is goinfer's speech recognition now against whisper.cpp (Whisper small, large-v3-turbo) and llama.cpp (Qwen3-ASR 0.6B), on an RTX 2070 SUPER and
on the Ryzen 9 5900XT's CPU? [IS-B6](../is-b6-audio-peers-2026-12/RESULTS.md) (build `1e7eb2e20`) read BEHIND in all six cells, and Qwen3-ASR on CUDA read 0.257 in
[a later run](../is-asrm-2026-12/RESULTS.md) (`34fdbbc0e`). Those rows describe builds from before the changes below.

**Reused unchanged** from IS-B6's [registration](../is-b6-audio-peers-2026-12/REGISTRATION.md) and [harness](../is-b6-audio-peers-2026-12/README.md): the 73 clips and
their order, the checkpoints and the peers' conversions of them, both peers' builds (whisper.cpp v1.9.6 `96ec4d982`, llama.cpp v1.2.0 `7b923e60a`; `run.sh` refuses other binaries), every
engine's flags and threads, the requests, the metric (served real-time factor, RTF, and WER), the warm-up, the void rule and its one re-run, the grader and its bands, and Immich paused. `asrm2.py` calls
that harness's own loop; it adds the ungraded passes, reads where each pass ran, and records the CPU's clock and temperature.

## The build

**Amended 2026-12-18, 23:05 PST, before any cell ran: two sessions, split by backend,** so that the CPU cells are measured once, after a CPU fix that is about to merge. Each session builds its own
binary from the head of `main` just before it starts, and every row names its commit.

- **Session A, the CUDA cells, then Voxtral:** the night of 2026-12-18/19. Its build (`-tags cuda`) **must contain #1927 (Whisper turbo in float16 on this card) and #1929 (Qwen3-ASR's whole
  encoder on CUDA)**; both are merged.
- **Session B, the CPU cells, then the 8-thread passes:** once the second CPU fix has merged (it spreads the one-core steps of Whisper's encoder over the cores), or is known not to be merging, or from 13:00 PST on
  2026-12-19 without it. The results say whether it is in. The build is untagged. **Amended 2026-12-19, 03:25 PST, after session A and before any CPU cell ran:** this read "or from 09:00 PST". The fix is
  built and measured and waits for a decision on its peak memory, and starting at 09:00 could measure the CPU cells just before it lands.

**Amended 2026-12-19, 05:43 PST, still before any CPU cell ran:** the fix that will merge is a later build of that change, in which Whisper's encoder also reuses one set of buffers a call. At this box's default 32 threads its
author measured it slower than the code before the change (large-v3-turbo 0.950x, small 0.848x) and 2.4 GB lower in turbo's peak host memory. So the expected r below changes for two cells, and each CPU ratio is
reported with both engines' peak host memory beside it. No graded setting, band or rule changes.

Each cell's four passes stay in one session. Session A may be graded and published first.

## Session C: the two Whisper CPU cells once more

**Added 2026-12-19, 10:20 PST, with session B's readings known** (build `678435ed0`: Whisper small 0.549, BEHIND; Qwen3-ASR 0.991 and large-v3-turbo 0.999, both AMBIGUOUS). The reason is that the code changes after session B: the
maintainer decided to go back from the encoder that session B measured (#1942's, `8a630e8d7`) to [the build before it](../is-p51-asr-x86-2026-12/fix2-whisper-encoder.md) (`7f6315eac`), which its author measured faster on this box at 32 threads.

- **Cells:** Whisper small, then large-v3-turbo, on the CPU, each goinfer, peer, peer, goinfer. Then one ungraded pass of each at 8 threads. The clips, peers, flags, bands, void rule and stopping rule are those below. It runs once.
- **Build:** the head of `main` after that change merges, with `whisper_encoder.go` and `whisper_program.go` in `internal/audio/` as they are at `7f6315eac`; the runner stops if they differ.
- **Expected r:** small 0.64 and turbo 1.4: IS-B6's 0.621 and 0.921 times that build's measured 1.034x and 1.521x. Expected peak host memory: about 1.25 GB and 8.0 GB.
- **What is published:** session C's two rows become the current Whisper CPU rows whatever they read. Session B's stay beside them, marked with their build.
- **CPU boost (added 2026-12-19, 13:02 PST, before any cell of session C ran):** every pass needs the kernel's boost setting at 1, as it was in sessions A and B, because another measurement on this box turns it off. The runner only
  reads the setting: at 0 it does not start. It is recorded before, during and after each pass, and a pass that sees any other value is void and runs once more under the void rule.
- **Qwen3-ASR is not repeated.** Its row stays session B's if the diff between the two builds leaves its path unchanged; the results say what the diff shows.
- **Wall time:** about 65 minutes (graded cells 50, 8-thread passes 10, the rest settling), budget 100.

## The six graded cells, each goinfer, peer, peer, goinfer, in this order

| backend | model | goinfer's precision | the peer's | expected r, from earlier records |
|---|---|---|---|---|
| CUDA | Whisper small | float32 | f16 | 0.35 |
| CUDA | Whisper large-v3-turbo | **f16**, encoder and decoder | f16 | 0.5 |
| CUDA | Qwen3-ASR 0.6B, **`--ctx 4096`** | int4 decoder, int8 head, float32 encoder | BF16 | 1.4 or more |
| CPU | Whisper small | float32 | f16, 4 threads | 0.53 with that build (0.63 as first registered) |
| CPU | Qwen3-ASR 0.6B, `--ctx 4096` | int4 decoder, float32 encoder; its head is read from the log | BF16, 16 threads | 0.98 |
| CPU | Whisper large-v3-turbo | float32 | f16, 4 threads | 0.87 with that build (first registered: 1.4 with the fix, 0.92 without) |

**`--ctx 4096` is needed on this 8 GB card**, as in the earlier rows: at goinfer's default context the KV pool leaves Qwen3-ASR's encoder no room and it runs on the CPU. The published row says so.

**Ungraded, one pass each, after the graded cells:** Voxtral Mini 3B on CUDA (goinfer only; llama.cpp refuses its audio at default settings), and goinfer at 8 threads (`GOMAXPROCS=8`) on each CPU
model. This box's clock collapses with 32 busy threads, goinfer's default ([why](../is-p51-asr-x86-2026-12/README.md)), so these show what the default costs here. They get
no band and don't replace a graded row.

## Rules

- **Band** (IS-B6's): r = goinfer RTF ÷ peer RTF, the median of the two pairs. **AHEAD** r ≥ 1.03, **BEHIND** r ≤ 0.97, otherwise **AMBIGUOUS**; also AMBIGUOUS if an engine's two
  passes differ by more than 5%. A WER difference over 1.0 point is called out as an accuracy difference, whatever the band.
- **Where it ran.** A graded CUDA cell counts only if both goinfer logs say so: for Whisper, encoder and decoder on `cuda` and nothing declined, with `f16` on both halves for turbo; for Qwen3-ASR, the
  layers, front end and projector on `cuda` throughout and all 74 requests decoded "on the resident path (prefill resident)". The preflight checks this before any graded pass and stops the run if it
  fails. If a graded pass fails it, the cell is published as what it was and is not re-run with other flags.
- **Void** (IS-B6's): a 1-minute load over 8.0, `MemAvailable` under the fit need plus 2 GB, over 2.0 cores of outside load, or the swap guard halting the server. A void pass runs once more after
  its cell; both are listed, and it is never averaged.
- **Stopping rule.** One run of each session; no re-run to move a band. A crash or an error is recorded as such. If the harness or the box fails before any graded pass of a session is read, that session
  may start again, and the lost one is listed.

## What each outcome means

Each graded row enters `docs/benchmarks.md` beside the old ones, whatever its band; the old rows stay, marked with their build. A cell still BEHIND stays open as performance work; AHEAD or AMBIGUOUS
opens nothing. No default and no guard changes.

## Cost and tier

- **Tier:** testing tier 2, because the numbers are published and only a served run against the peers gives them. Session A at night, session B by night or day; the void rule is the same for both.
- **Instrument:** IS-B6's served harness. **Stopping rule:** above.
- **Expected wall time,** from IS-B6's pass times and the fixes' records: session A about 15 minutes (preflight 2, graded cells 6, Voxtral 3, settling 4), budget 40; session B about 90 (preflight 1, graded cells 65, of
  which turbo is 45, the 8-thread passes 14, settling 10), budget 140. A one-clip dry run goes before each.
