- **`--chat-template` for `goinfer-serve` and `goinfer-chat`, a Jinja fallback, and no Hermes tools on LFM2.** By
  default (`auto`) a checkpoint whose chat template no native renderer recognizes is now prompted through its own Jinja
  template, with goinfer's Jinja engine, instead of falling back to raw completion; the banner says `[chat: jinja]`.
  `--chat-template` (per served model: `chat-template=`) chooses instead: `native`, `jinja` (the checkpoint's own
  template even where a native renderer matches, with `--thinking on`/`off` setting its `enable_thinking`), a family
  name, `@FILE` for a Jinja template file, or `raw`; in Go, `chat.ResolveTemplate` does the same. LFM2 and LFM2.5, whose
  templates have ChatML turns but write tool calls as `<|tool_call_start|>[pythonic calls]<|tool_call_end|>`, no longer
  advertise tools: goinfer renders their turns and no longer prompts, parses or constrains a Hermes JSON call form the
  model was not trained to write.
