- **Go library usability fixes across `infer`, `decoder`, `tokenizer`, `constrain` and `backend/metal`.**
  `backend/metal` now compiles as a no-op package off `darwin`, so Go programs can blank-import
  `_ "github.com/townsendmerino/goinfer/backend/metal"` without platform build tags; `decoder.Load` with
  `decoder.DefaultOptions()` now resolves `NativeExpertsDefault` before choosing the `.giw` sidecar route, turns
  `EmbedInt4Default` off on Metal, skips parent-directory `generation_config.json` files for bare `.gguf` paths, and
  honours `RequireBackend` when `Backend: "auto"` resolves to `"cpu"`. `tokenizer.Load` sniffs `.giw` bundles and
  extracts only the embedded tokenizer section without reading the weights. `constrain.GrammarFromStruct` now accepts
  JSON `null` for Go pointer fields `*T`. `infer` adds `Model.EmbedQuery`, `Model.RecommendedSampling` (with
  `decoder.SamplingParamsFor`), `Options.ReasoningBudget` (auto-capped by default, and skipping empty-answer truncated
  reasoning turns in `Session.StreamChat`), always-thinking prompt closure in `GenerateStruct`, `WithDirectLoad`,
  `WithContext`, `WithModifyOptions`, and `Turn`, `ThinkMode` and `Assistant` conveniences.
