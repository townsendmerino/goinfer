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

Run 1 (`run1/`, 11:51–12:12 PST, branch at `c78e631e`, `main` at `e2821a0f`, template rule at `11af829ab`) measured all three
arms. Its 8B thinking-on rows showed Qwen3's thinking-on prompt leaves the block to the model, which sometimes writes none, so
the branch now renders a Qwen3 thinking-on history turn with a block only when it has reasoning (`HistQwen3Think`). Run 2
(`run2/`, 12:26–12:30 PST, branch at `9880ae64`) re-measured the branch with `-log-token-ids`, and `explain.py` reads each miss
from the generated ids. Qwen3.5's rule did not change between the runs, so run 1's 35B rows and answer check stand.

**Reuse.** Requests whose reused tokens equal the previous request's prompt plus reply, exactly:

| model | thinking | `main` (#1667), run 1: in a turn | new question | branch, run 2: in a turn | new question |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | off | 0/18 (short 197–422) | 0/8 (short 271–387) | **20/20** | **8/8** |
| Qwen3.6-35B-A3B | on | 5/17 (short 197–661) | 8/8 | 17/18 (short 24) | 8/8 |
| Qwen3-8B, `--kv i8` | off | 0/21 (short 23–30) | 0/8 (short 6–31) | 21/23 (short 25, 26) | **8/8** |
| Qwen3-8B, `--kv i8` | on | 17/17 | 7/8 (short 25) | 17/17 | 7/8 (short 25) |

The answer check's branch arm adds 149/149 in a turn and 60/60 at a new question on the 35B with thinking off.

Against the registered pass (every thinking-off request exact): **met on the 35B** (28 of 28 here, 209 of 209 in the answer
check); **not literally met on the 8B**: 29 of 31, every new question exact, 21 of 23 in a turn. Both 8B misses follow a reply
that spelled `<tool_call>` out as text, below, which no history rendering can reproduce.

Every branch miss is the model's output, not the rendering (`run2/misses-*.txt`):
- Three (two 8B thinking off, one 35B thinking on): the model spelled `<tool_call>` out as plain-text tokens (`<`, `tool`,
  `_call`, `>`) instead of the special token. The text is the same; the history re-encodes it to the special id, so the next
  request reuses the prompt and re-prefills that one reply. Only carrying the generated ids back avoids it.
- One (8B thinking on): Qwen3 wrote `<think>\n</think>\n\n`, an empty block with one newline. With no reasoning returned, that is
  indistinguishable from a reply with no block, which is the more common case under Qwen3's thinking-on prompt.

**Answers** (run 1, 35B, thinking off): template rule 53/60 correct, branch 55/60; malformed calls 0 and 0. Turn 1 matched in
30 of 30 pairs (the determinism check). Discordant pairs: turn 2 none; turn 3 the template right and the branch wrong 2, the
other way 4. The branch is above T − 2, so it is kept. At each new question the template rule reused 0 of 20,498 tokens and the
branch 21,126 of 21,126.
