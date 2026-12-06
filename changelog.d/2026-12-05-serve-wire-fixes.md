- **`serve`: two wire-format fixes.** An empty-string input to a decoder-backed `/v1/embeddings` model now answers 400
  instead of 500. A generation that fails midway through a streamed `/v1/responses` turn with tools is now reported as a
  Responses `error` event, as it already was without tools, instead of a Chat Completions error frame.
