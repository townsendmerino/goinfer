- **`decoder.DefaultOptions()` and a root `goinfer` package.** `decoder.DefaultOptions()` returns the `decoder.Options`
  `goinfer-serve` and `goinfer-chat` load with when no flag is given (int4 weights, the per-family KV cache, `Backend:
  "auto"` and the rest of `docs/use-from-go.md`'s table), so a library program answers as the server does without
  copying the table; the embed example starts from it. `go get github.com/townsendmerino/goinfer@latest` now resolves a
  documented root package that points at `decoder`, `tokenizer`, `chat`, `constrain` and `server`. `decoder.DefaultOptions`
  and `constrain.JSONSchema` are in the Hard API tier (`docs/api-tiers.md`).
