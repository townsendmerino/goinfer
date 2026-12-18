- **Constrained tool calls on Gemma 4, gpt-oss and Llama 4.** On Gemma 4 and gpt-oss a named `tool_choice` was a 400 and
  `required` / `any` was only checked after the reply. Both are now held by a grammar from the first token to a call to an
  offered tool with arguments its schema admits, and `auto` is held from the call's opener; `/v1/models` reports
  `forced_tool_call: grammar`. A forced gpt-oss call is written without an analysis message first. Llama 4's first released
  template, whose calls are JSON, is now rendered natively (`--chat-template llama4`) with constrained calls; the later
  template's `[name(key="value")]` calls are still returned as text. On families with their own call markup (these two,
  DeepSeek-V3, Ministral 3, Phi-4-mini), `auto` with a single tool no longer forces a call. In Go:
  `constrain.BareKeyToolCallsGrammar`, `chat.Llama4`, and more than one wrap for `constrain.NamedToolCallsGrammar`.
