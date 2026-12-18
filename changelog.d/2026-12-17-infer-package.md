- **`infer`: a chat turn or a filled-in Go struct in a few lines.** `infer.Open` loads a model's weights, tokenizer and
  chat template together, from a GGUF, a `.giw`, a safetensors directory or an `hf:` reference, with
  `decoder.DefaultOptions()`. `Model.Chat` and `Model.StreamChat` answer a conversation as `goinfer-serve` encodes it,
  with a thinking model's reasoning kept apart, and `infer.GenerateStruct[T]` returns a `T` whose shape the decoder was
  held to. The package is Experimental (`docs/api-tiers.md`); `apps/examples/chat` and `docs/use-from-go.md` show it.
