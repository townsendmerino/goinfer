// Package phi4 renders the chat templates of microsoft/phi-4 (ChatML's turns with `<|im_sep|>`, no tools) and
// microsoft/Phi-4-mini-instruct (`<|system|>` … `<|end|>`, tools in the system turn between `<|tool|>` and `<|/tool|>`),
// and reads Phi-4-mini's `<|tool_call|>[…]<|/tool_call|>` calls.
package phi4
