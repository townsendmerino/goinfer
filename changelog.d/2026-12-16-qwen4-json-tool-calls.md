- **A Qwen 4 reply that writes a tool call as JSON keeps the call, and a call quoted inside an argument is no longer run.** A
  complete `<tool_call>` block holding `{"name": ..., "arguments": {...}}`, the ChatML form, is now read beside Qwen 4's own
  XML form; before, it was dropped. A block now ends where its call does: a file being written that contained `<tool_call>`
  text used to lose the write and give the quoted calls instead. Arguments that are not an object, and text after the JSON, give
  no call.
