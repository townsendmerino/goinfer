- **A Qwen 4 reply that writes a tool call as JSON keeps the call.** A complete `<tool_call>` block holding
  `{"name": ..., "arguments": ...}`, the ChatML form, is now read beside Qwen 4's own XML form; before, the call was dropped
  and the client got a reply with no tool call in it. A block cut off before `</tool_call>` is still ignored.
