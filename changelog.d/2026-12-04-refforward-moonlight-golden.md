- **Tests: the Moonlight-16B golden comes from refforward, on a new prompt.** The old prompt's second greedy token was an
  exact tie in bfloat16, so the continuation check rested on tie-breaking. The new prompt has no near-tie at any step.
  Test bars are unchanged.
