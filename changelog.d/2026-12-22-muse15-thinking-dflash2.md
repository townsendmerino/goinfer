- **Muse Glimmer 1.5 reasoning budgets and DFlash-2 host drafter support.** `chat.MuseGlimmer()` now implements
  `thinkingEncoding` and builds a channel-transition reasoning budget that watches ` to=self<|message|>` and forces
  `<|eom|><|start|>assistant to=user<|message|>` when `-reasoning-budget` or Anthropic `thinking.budget_tokens` expires.
  `internal/runtime/blockdraft` now parses and executes `DFlash2DraftModel` checkpoints (grouped dynamic causal
  convolutions, sliding-window bidirectional block attention, and low-rank bilinear candidate path selection) on the host
  via `LoadDFlash` / `LoadDFlashDrafter` while keeping resident GPU streaming (`OpenDFlash`) guarded until device kernels
  land.
