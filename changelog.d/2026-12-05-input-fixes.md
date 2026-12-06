- **Fixed: tokenization, streamed replies, structured output, prompt rendering and model download edge cases.** Several
  of these change prompt ids or output for inputs that run today:
  - User text holding a non-special added token now encodes as its single id, as Hugging Face's tokenizer and llama.cpp
    do (Gemma 3 user text `<table>` was `[236820 5127 236813]`, now `[168]`; Gemma 3's newline, tab and space runs and
    HTML tags are such tokens). The chat template's own markers (`<start_of_image>`, `<think>`, `<tool_call>` and their
    closers, by family) still stay literal, so user text cannot write one.
  - A tokenizer.json with a Metaspace pre-tokenizer (Mistral's shape) now encodes with its `▁` word prefix and split, as
    Hugging Face does: Mistral v0.1's `Hello world` was `[16230 1526]`, now `[22557 1526]`. A Metaspace shape it cannot
    reproduce is refused at load.
  - A streamed tool request whose reply mentions the tool-call tag without making a call now streams the whole reply,
    as the non-streamed response already returned it: `Use the <tool_call> tag` used to stream `Use the`.
  - Gemma 4 tool-call arguments replayed into a prompt print numbers as the model's template does (`1000000`, not
    `1e+06`); Inkling 2 tool arguments keep `<`, `>` and `&` as written instead of `\u003c`; a JSON Schema enum value
    holding U+2028 or U+2029 now matches the bytes the model writes.
  - `GrammarFromStruct` only accepts documents that decode into the struct: a number or bool field tagged `,string`
    takes a quoted value (`{"n":"5"}`, not `{"n":5}`); a type with its own `UnmarshalJSON` (other than `time.Time` and
    `json.RawMessage`) and a string field tagged `,string` are refused; a type that decodes through `UnmarshalText` is a
    string; an embedded pointer to an unexported struct is skipped.
  - Gemma 4 tool-call arguments keep the digits of integers past 2^53, and a bare `inf` or `nan` no longer empties the
    call's arguments. A JSON Schema `minItems`/`maxItems` of 2^63-1 is refused instead of compiling to no limit;
    `SchemaFromStruct` no longer crashes on a nested type that embeds a pointer to itself; `NewLazyMasker` with no
    trigger no longer panics.
  - `goinfer cache` (and the web UI's cache list) no longer crashes or lists a complete split model as incomplete when a
    shard's name holds characters whose lowercase is longer; a file whose name holds `#`, `?` or `%` now downloads by its
    own name; a pinned `demo:` model is checked against its pinned digest even when Hugging Face declares none.
