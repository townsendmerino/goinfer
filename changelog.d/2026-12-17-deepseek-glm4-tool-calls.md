- **DeepSeek-V3 and GLM-4.5 chat templates, with tool calls.** A checkpoint carrying DeepSeek-V3's (or V2.5's) or
  GLM-4.5's released chat template is now recognized and rendered natively, byte for byte as the template renders it.
  DeepSeek-V3's tool calls are parsed and constrained: a `required` or named `tool_choice` holds the call to an offered
  tool's name and its arguments schema from the first token, and `auto` from the call marker. GLM-4.5's XML calls
  (`<tool_call>` with `<arg_key>` / `<arg_value>` pairs) are parsed, its `<think>` reasoning is split off, and
  thinking can be turned off; its calls are not constrained, as its argument values are not JSON.
