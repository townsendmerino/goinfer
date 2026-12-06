- **Fixed: model download, structured output and Gemma 4 tool-call edge cases.** `goinfer cache` (and the web UI's cache
  list) no longer crashes or lists a complete split model as incomplete when a shard's name holds characters whose
  lowercase is longer; a file whose name holds `#`, `?` or `%` now downloads by its own name; a pinned `demo:` model is
  checked against its pinned digest even when Hugging Face declares none. A JSON Schema `minItems`/`maxItems` of 2^63-1 is
  refused instead of compiling to no limit; `SchemaFromStruct` refuses a nested type that embeds a pointer to itself
  instead of crashing; `NewLazyMasker` with no trigger no longer panics. Gemma 4 tool-call arguments keep the digits of
  integers past 2^53, and a bare `inf` or `nan` no longer empties the call's arguments.
