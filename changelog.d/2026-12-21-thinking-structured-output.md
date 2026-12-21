- **Structured output (`response_format` JSON Schema and JSON object) and `infer.GenerateStruct` suppress reasoning on
  thinking models whose prompts do not open a think block, including Qwen3 and `gpt-oss` (Harmony).** Previously only
  templates whose generation prompt already ended inside an open `<think>` block switched to thinking-off rendering
  under a token-0 grammar, so models that open `<think>` at token 0 (such as Qwen3, GLM-4.5 and Inkling 2) or emit an
  analysis channel first (`gpt-oss` / Harmony) had their opening reasoning tokens masked out by the JSON grammar and
  produced malformed answers. Thinking templates now render their thinking-off prompt form (`<think>\n\n</think>\n\n`,
  `/nothink` or closed thought scaffold), and Harmony opens `<|channel|>final<|message|>` directly for structured
  output while keeping `<|start|>assistant` for grammar-forced tool calls. Verified with `goinfer-serve check` on
  `Qwen3-8B-Q4_K_M.gguf` and `gpt-oss-20b-MXFP4.gguf` (`{"type":"integer"}` → `366` on both).
