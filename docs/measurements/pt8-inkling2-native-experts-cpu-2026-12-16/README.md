# PT8: Inkling 2's native low-bit experts against re-packed int4, CPU decode (nobara, 2026-12-16)

**Registered 2026-12-16 06:18 PST, before the first timed cell.** Results are appended below this registration, which is not
edited after the run starts. Approved by Francis 2026-12-14 about 20:20 PST ("Run it on the CUDA box"); row PT8 in the
notes repo's v0.27.0 follow-up task list; goinfer #1583.

## Question

The v0.27.0 notes ("Known gaps") say an Inkling 2 GGUF with low-bit experts runs on the CPU "about three times slower per
position" with `--native-experts` on than re-packed (`--native-experts=false`), from one unrecorded run. aikit v2.2.4 (PT15,
`docs/measurements/pt15-inkling2-lowbit-cpu-2026-12-15`) has since vectorized those formats. What is the per-token CPU decode
ratio, native ÷ re-packed, at the release and at the tree carrying aikit v2.2.4?

## Code points

- **T0:** tag `v0.27.0` (`3e61316ee`), aikit v2.2.1 (scalar native kernels), built from source.
- **T1:** goinfer #1800's head `0b913769d` (aikit v2.2.4; #1800 was still open at registration, all checks green), i.e.
  `origin/main` `412854613` plus the pin bump.
  **Note added 06:20 PST, before the first timed cell:** #1800 merged as `da08b3bd7` while this registration was being
  pushed; `git diff 0b913769d da08b3bd7` is empty, so T1 is `main` at `da08b3bd7` and the binary built from `0b913769d` is it.

## Instrument

`pt8_bench_test.go.txt` (this folder): an in-process harness dropped into `decoder/` at each code point and built with
`GOWORK=off go test -c -tags pt8` (go.mod's aikit pin, not a local checkout). One process per code point loads the model
twice and holds both: **A** = `NativeExperts: true`, **B** = `NativeExperts: false` (experts re-packed to int4). Both arms
otherwise `Options{Quant: "int4", DirectLoad: true, Backend: "cpu", KVQuant: "auto"}`. `GOMAXPROCS=32` (the machine default
on this 16-core / 32-thread Ryzen 9 5900XT; PT15 used the same). Run by `run.sh` under the exclusive timing lock, Immich's
two containers paused for the run and resumed on exit.

- **Model:** `~/models/inkling-2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf` (9,138,716,608 bytes, local NVMe; not `/srv/models`).
- **Prompt:** fixed, `"Once upon a time, there was"` encoded by the GGUF's own tokenizer with BOS, fed one token at a time.
- **Decode:** 16 greedy (argmax) tokens after the prompt, each `forward` call timed; fresh KV cache per cell.
- **Metric:** ms per token = mean of the 16 decode-step times in a cell (prefill reported, not graded).
- **Fit check (done, untimed, 06:14 PST):** both arms load at both code points; the process with both models resident
  peaked at 19.3 GiB `VmHWM`, 0 swap, `MemAvailable` 42 GiB after both loads.

## Order and stopping rule

Per code point: one warmup cell per arm (not graded), then **4 blocks of A B B A**, fixed; no early stop. T0's process runs
first, then T1's. Per block, ratio = mean(A1, A2) ÷ mean(B1, B2); a block is one pair. The reading per code point is the
**median of the 4 block ratios**, with how many blocks have A slower. Before each cell the harness waits (up to 10 min)
for the 1-minute load average to fall to 7.0, since the previous cell's own 32 threads raise it.

## Void rule

A cell is void if, at its start, the 1-minute load average is above **8.0** (half of 16 cores), or `MemAvailable` is below
**2.5 GiB** (the cell loads nothing new: both models are resident, and its KV and scratch are under 0.5 GiB; plus the 2 GB
margin). A void cell is re-run in place in the same order, listed in the record, never averaged.

## Outcomes, for each code point's median ratio R (native ÷ re-packed)

| R | reading for the notes' "about three times slower" |
|---|---|
| 2.5 ≤ R ≤ 3.5, and 4/4 blocks native slower | holds: "about three times" now has a record |
| 2.3 ≤ R < 2.5 or 3.5 < R ≤ 3.7 | ambiguous, parked: report the number, no verdict on the wording |
| R < 2.3 or R > 3.7 | differs: the number goes to Francis |
| 0.95 ≤ R ≤ 1.05 | no measurable per-token cost (a sub-case of "differs") |
| R < 0.95 with 4/4 blocks native faster | native is faster (a sub-case of "differs") |

T0 grades the release's sentence. T1 says whether aikit v2.2.4 changes it: T1 "changes the picture" when its reading falls
in a different row from T0's. Either way the wording of CHANGELOG or release text is Francis's, not this record's.
Also reported, not graded: T1 native ÷ T0 native (two processes in one session, not interleaved), peak `VmHWM`, and
whether each arm's final-logits hash is the same in every cell of its process.
