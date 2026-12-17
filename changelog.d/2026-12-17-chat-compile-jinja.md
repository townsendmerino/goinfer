- **`chat.CompileJinja`: any Hugging Face chat template, in pure Go.** A zero-dependency interpreter for the Jinja2 subset
  chat templates use (`internal/chat/jinja`: whitespace control, `for`/`loop.*`, `if`, `set` and `namespace()`, macros,
  slices, tests, `raise_exception`, `tojson`, `strftime_now`, and the string, list and dict methods templates call)
  renders a checkpoint's own template to a `chat.Template`. It matches Hugging Face byte for byte on every committed chat
  golden, the thinking goldens and the SmolLM3, Olmo 3, DeepSeek-V3 and GLM-4.5 templates. Only the vocabulary's control
  tokens that the template itself writes become special segments, so a marker typed into a message, a system prompt or a
  tool declaration stays text. A template's `raise_exception` refuses the conversation through `CheckTurns`
  (`chat.ErrRefused`). Evaluation has step, depth and output limits.
