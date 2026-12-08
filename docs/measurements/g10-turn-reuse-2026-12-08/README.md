# G10: Qwen3/Qwen3.5 history think blocks, prefix reuse and answers (2026-12-08)

## Registration

Written before the run. Tier 1: real models, by day, on an RTX 2070 SUPER 8 GB (CUDA), checkpoints from local NVMe, served
as tack serves them: `-ctx 32768`, Qwen3.6-35B-A3B q4_k_m with `-moe-cache-experts`, Qwen3-8B q4_k_m with `--kv i8`.

Arms: **T**, the template's own rule (`main` before #1667); **M**, `main` with #1667 (a block only on a turn with
reasoning); **B**, this branch (every history turn keeps its block, empty without reasoning).

**1. Reuse (the acceptance).** `drive.py` replays seeded three-turn tool conversations (a tool loop, then two new
questions), greedy, with thinking off and with thinking on (reasoning sent back, as tack sends its thinking blocks). For
every request after the first, `reuse.py` compares the tokens reused with the previous request's prompt plus its reply.
- Arms M and B, 4 conversations per model and mode.
- Pass: in B, every request with thinking off reuses exactly the previous prompt plus reply, inside a turn and at a new
  question. Thinking on is reported as measured; a shortfall there is explained by its tokens, not argued away.

**2. Answers.** Does B make the 35B answer follow-up questions worse than the format it was trained on (T)? 30 conversations
per arm, thinking off (tack's mode). Turn 1 renders the same in both arms, so turns 2 and 3 are matched pairs that differ
only in the history blocks.
- Metric: correct graded items out of 60 per arm (turn 2: warmest city, a difference, yes or no; turn 3: a new tool call
  and the right number), and malformed tool calls. Turn 1's answers must match across arms, or the run is void.
- Decision: B correct ≥ T − 2 and B malformed ≤ T + 1: keep B. B from T − 3 to T − 5: ambiguous, parked for the
  maintainer. B ≤ T − 6: do not ship B.
- Stopping rule: one pass per arm. A void pass (load failure, CPU fallback, crash, turn-1 mismatch) is rerun and listed.

An earlier attempt the same morning, against the template rule only, is void: its run script left out
`-moe-cache-experts`, so the 35B fell back to the CPU, and it was stopped before any conversation was graded.

## Result

(filled in after the run)
