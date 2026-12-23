- **`goinfer-serve` opt-in `--cors-origins`, multi-turn vision prefix reuse, SDK error envelopes and CLI parity.**
  `--cors-origins` enables `OPTIONS` preflights and CORS headers for listed browser origins on `/v1/*` and `/health`
  (or `*` when `--api-key` is configured), while cross-origin browser access stays off by default on loopback and
  `/web/*` remains same-origin only. Text follow-ups after an image turn on `/v1/chat/completions`, `/v1/messages`
  and `/v1/responses` keep the image in its original turn so chronological history and prompt-prefix KV reuse hold.
  `goinfer-serve` now accepts `min_p` on request bodies, applies checkpoint `repetition_penalty` defaults, formats
  middleware and halt `503` responses as SDK-compatible OpenAI and Anthropic error envelopes, guards cross-encoder
  rerankers and cross-modality model names cleanly across endpoints, answers `GET /` with a status summary when
  `--web` is off, forwards ambient `HF_TOKEN` credentials on `hf:` model loads, and adds `models`, `cache` and `fit`
  subcommands alongside `-h` / `--help` on standard output.
