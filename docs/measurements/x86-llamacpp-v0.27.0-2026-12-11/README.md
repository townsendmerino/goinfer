# x86 CPU against llama.cpp at the v0.27.0 candidate (2026-12-11)

**Answer.** Not run yet. This file is the registration, written and committed before any cell.

## Registration (written 2026-12-11, before any cell)

**Question.** Where does goinfer at `a932c0499` (the v0.27.0 candidate, aikit v2.2.1) stand against the same llama.cpp
binary on the rows of the 2026-12-05 comparison ([`ks16-x86-llamacpp-2026-12-05`](../ks16-x86-llamacpp-2026-12-05/README.md))?
Reported, not a gate: no new bar, and nothing ships or stops on it.

**Prior readings.** No x86 comparison against llama.cpp has been run since 2026-12-05. The two later x86 runs on the same
machine on 2026-12-05 (KS17 and its second arm) were in-process kernel microbenchmarks of the int4 prompt tile, not engine
comparisons, and the 2026-12-09 attention worker-cap re-screen (PF8e) was an in-process A/B. None of them is a ratio
against llama.cpp.

**Instrument.** The 2026-12-05 harness, unchanged except for the goinfer binary and one void term (below): one server
process a cell, a warm-up request never read, then per depth the 2026-12-05 request counts (0.5B and 1.5B: 4 at 128,
3 at 512, 1 at 3,900; phi3-mini: 3, 1, 1; 7B: 3 at 128, 2 at 512; gpt-oss 20B: 3 at 128), one streamed request giving
both the first-token time and the decode rate, a new prefix on every request, greedy, context 4096, 64 tokens out.
goinfer at its default width (32 workers) with the product's default flags plus the harness's `-backend cpu -ctx 4096`
(the harness also passes `-quant int4` to the three Qwens, which is the default); llama.cpp at its default (16 threads)
with `-ngl 0`. The GPU hidden from both (`CUDA_VISIBLE_DEVICES=-1`).

**Window.** The 20 comparison cells only: five models (1.5B, 0.5B, phi3-mini, 7B, gpt-oss 20B, in that order) × two
engines × two passes, pass 2 in the reverse engine order. **No profile pass.** Boost off (3.3 GHz ceiling) for the whole
window, under the exclusive timing lock. Expected wall time: about 25 to 30 minutes (the 2026-12-05 window's 20 cells
took 22.5 minutes), plus 1 to 3 minutes for each void cell's re-run.

**Metric and bands, exactly as 2026-12-05 graded them** (its `grade.py`, run unchanged with this window's cells as new
and the 2026-12-05 window's cells as old). In each pass, each engine's median over a row's requests; r is goinfer's
speed ÷ llama.cpp's in the same pass (first token: llama.cpp's time ÷ goinfer's; decode: goinfer's tokens a second ÷
llama.cpp's); a row's r is the mean of its two passes. First rule that holds: **AMBIGUOUS** if either engine's two
passes differ by more than 5%; **AHEAD** if both passes' r are above 1.03; **BEHIND** if both are below 0.97; **LEVEL**
if both lie in 0.97 to 1.03; otherwise AMBIGUOUS. A decode row with a reply shorter than 32 tokens is dropped.
gpt-oss 20B's first token is reported, not graded (as on 2026-12-05). 23 graded rows.

**Movement against 2026-12-05.** Reported row by row beside the 2026-12-05 r, with goinfer's own speed new ÷ old and
llama.cpp's own speed new ÷ old (the grader's columns). Described, not graded: a goinfer move inside 0.97 to 1.03 is
called unchanged; a llama.cpp move outside 0.97 to 1.03 flags the row as cross-session drift on the peer's side, and the
same-pass r is still the reading.

**Void rule.** A cell is void, re-run once at the end of the window, listed, and never averaged in, when: the box is not
quiet at its start within 5 minutes (CPU idle under 97% or the 1-minute load average over 8.0, half the 16 cores);
**MemAvailable at its start is under that model and engine's 2026-12-05 peak plus 2 GiB** (the heavy-load rule's memory
term, the one addition to the harness); boost does not read 0 at its start and its end; the median clock of its busy
ticks while reading a prompt or while decoding is under 2.8 GHz; the server is on the GPU; or the server swapped
(its own VmSwap above 0; system swap is recorded, never a void). A row whose cell and re-run are both void is reported as
not measured. A load the fit or swap guard refuses is reported as refused.

**What the release notes say, by outcome.**

- **Every graded row BEHIND (as on 2026-12-05):** "On an x86 CPU (AMD Ryzen 9 5900XT, boost off), goinfer v0.27.0
  reaches X to Y× llama.cpp's speed to the first token and A to B× in decode on the graded rows (2026-12-05:
  0.50 to 0.72× and 0.60 to 0.90×)", with the row-by-row table beside 2026-12-05's r.
- **Some rows LEVEL or AHEAD:** the same sentence, with those rows named and their r given; LEVEL is said as "level
  with", never "faster".
- **AMBIGUOUS rows:** their r is given and called inside the run's spread; they are not counted toward either end of a
  range claim.
- **Void, not measured or refused rows:** named as such, left out of the range.

## Setup

To be filled from the run: machine, commit, aikit version, llama.cpp build and checksums, boost state, thermal note,
checkpoint paths, the load banners' KV and attention worker settings, and peak memory.
