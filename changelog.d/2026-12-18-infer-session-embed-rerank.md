- **Package `infer` holds a conversation, embeds and reranks.** `Model.NewSession` keeps the turns and their KV, so each turn
  runs only its new tokens; `Reply.Reused` says how many were not run again. `Model.Embed` returns unit vectors from a decoder
  trained as an embedder or from an encoder checkpoint, which `infer.Open` now takes. `Model.Rerank` orders documents by a
  query with the scoring behind `POST /v1/rerank`. Experimental. See `docs/use-from-go.md`.
