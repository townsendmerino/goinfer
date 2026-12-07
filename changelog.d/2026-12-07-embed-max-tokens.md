- **`/v1/embeddings` takes `"truncate": true`, and `--embed-max-tokens` lowers EmbeddingGemma 2's input limit.** A text input to
  EmbeddingGemma 2 may be up to 8,192 tokens, the prompt and `<bos>`/`<eos>` included; `goinfer-serve --embed-max-tokens N` (3 to
  8192; 0, the default, is the model's own context) lowers that. An input over the limit is still a 400, since a silently cut
  input embeds a different text than the one sent, unless the request sends `"truncate": true` (TEI's and Ollama's field): it is
  then cut to the limit, the prompt and the text's first tokens kept and `<eos>` last, and `usage` counts the tokens embedded. The
  other embedding models cut at their own max length, ignore `truncate`, and refuse the flag at startup.
