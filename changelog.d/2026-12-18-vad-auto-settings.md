- **`chunking_strategy=auto` uses the settings that were checked, and cutting a clip no longer changes its language.**
  - `auto` now keeps 300 ms on each side of speech (it was 30 ms) and up to 1 s of the silence between two stretches (it kept
    none). `server_vad` is unchanged.
  - With no `language` in the request, it is detected from the whole clip before it is cut, so `chunking_strategy` no longer
    turns an English clip into another language. This is true of `auto` and `server_vad`.
  - `POST /v1/audio/translations` takes `chunking_strategy` too; OpenAI does not document it there.
  - Without `chunking_strategy` nothing changes.
