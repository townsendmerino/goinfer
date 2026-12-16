- **Qwen 4 prompts are rendered by a port of the checkpoint's own chat encoder, `encoding_qwen4.py`.** A Qwen 4 checkpoint,
  safetensors (`tiktoken.model`, detected by its `tokenizer_class`) or GGUF, now gets the reference's prompt and token ids:
  the reasoning-effort system turn, `<think>` handling, tools and tool calls in Qwen's XML form, tool results reordered to
  their calls, and every system or developer message as its own system turn where it stands (served requests included;
  other families still merge leading system messages and turn a later one into a user turn). Tool-call arguments and tool
  definitions are written as the reference writes them, numbers in Python's form and the client's function object kept
  whole (an empty `description`, `strict`); text in a message that spells `<|fim_prefix|>` or another added token stays
  text on the safetensors load, as `tiktoken` keeps it. Where the reference raises, goinfer answers 400: tool-call arguments that are
  not a JSON object or a list of objects, and `reasoning_effort` `medium`, which Qwen 4 does not take. `reasoning_effort`
  `xhigh` and `off` now reach the families that take them from `serve`, `goinfer-chat --reasoning-effort`, `/effort` and
  `--batch`; on Inkling 2 an `xhigh` request now gets effort 0.99, where it used to be dropped and get the default 0.9.
  New public API: `chat.Qwen4`, `chat.Meta.TokenizerClass`, `chat.Tool.Definition`, `chat.RequestEffort`,
  `chat.ErrRefused`, and `Template.CheckTurns`, `CheckReasoningEffort` and `SystemTurnsInPlace`.
