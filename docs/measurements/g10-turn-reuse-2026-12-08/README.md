# G10: Qwen3.5/3.6 history blocks and answer quality (2026-12-08)

## Registration

Written before the run. Tier 1: one real model, by day, ungraded by time.

- **Question.** With thinking off, does rendering the empty `<think>\n\n</think>\n\n` block on every history assistant turn
  (arm B, this branch) make Qwen3.6-35B-A3B answer follow-up turns worse than the template's own rendering, which drops the
  block on turns before the last user query (arm A, `main` at the branch base)?
- **Instrument.** `drive.py`: 30 seeded three-turn conversations with one tool (`get_weather`), greedy, `enable_thinking`
  false. Turn 1 runs the tool loop to an answer and renders the same in both arms. Turn 2 asks a graded question about turn
  1's results (warmest city, a difference, yes or no). Turn 3 ("And <city>?") needs a new tool call and the right number.
  So turns 2 and 3 are matched pairs whose prompts differ only by the history blocks.
- **Metric.** Correct graded items out of 60 per arm, plus malformed tool calls. Turn 1's answers must match across arms
  (a determinism check; a mismatch voids the run).
- **Decision.** B correct ≥ A − 2 and B malformed ≤ A + 1: keep the uniform block as the default. B from A − 3 to A − 5:
  ambiguous, parked for the maintainer (offer it as an option instead). B ≤ A − 6: do not ship it as the default.
- **Stopping rule.** One pass per arm. Rerun only a void pass (load failure, crash, turn-1 mismatch), and list it.
- **Also recorded, not gated.** Prefix reuse at each turn's first request, as a share of the previous request's prompt
  plus reply (tack's measure: about 100% expected in B, far less in A).

Box: RTX 2070 SUPER 8 GB, CUDA; checkpoint `qwen3.6-35b-a3b-q4_k_m.gguf` from local NVMe; `-ctx 8192 -thinking off`.

## Result

(filled in after the run)
