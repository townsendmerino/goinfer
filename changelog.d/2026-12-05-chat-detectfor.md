- **Added: `chat.DetectFor` and `Template.PrepareTokenizer`, so a library caller encodes a prompt as the server does.**
  `chat.DetectFor(tk)` detects the tokenizer's chat template and prepares the tokenizer for it; for a template you
  name (`chat.GlmOCR()`), call its `PrepareTokenizer(tk)` once. `tk.EncodeSegments(tmpl.RenderSegments(...))` then
  gives the server's token ids: user text matches the tokenizer's non-special added tokens (Gemma 3's newline and tab
  runs and HTML tags), and the template's own markers stay literal in it. A tokenizer paired through `chat.Detect`
  alone keeps the older encoding, which splits those tokens (Gemma 3 user text `<table>`: `[236820 5127 236813]`
  there, `[168]` here). The `structured`, `confidence`, `embed` and `invoice` examples now take this path; `embed`
  also encodes through `RenderSegments` and `EncodeSegments` instead of `Render` and `Encode`, so text in its prompt
  can no longer forge a template marker.
