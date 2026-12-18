- **`serve check` now tests whether a model picks the right tool, not only whether it can call one.** The new `tools, selection` row
  gives four coding jobs (an edit, a file range, a search, a command) that name no tool, among 11 tools, and fails unless each gets
  the right call with arguments that fit its schema. It says what came back instead: a call to a tool that was not offered, a call
  written as a markdown-fenced block, the wrong tool, or no call. The new `tools, forced call` row sends `tool_choice: "required"`
  and reports the model's `forced_tool_call` (`grammar`, `post-check` or `off`). A model that passed the check before can fail it
  now: Qwen2.5-Coder-1.5B `q4_k_m` does, as it did under a real agent.
