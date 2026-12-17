- **`POST /v1/audio/transcriptions` streams with `stream=true`.** A Whisper model sends OpenAI's server-sent events:
  a `transcript.text.delta` as each 30 s window's text is decoded, then `transcript.text.done` with the whole text. Only
  `response_format` `json` and `text` stream; the others, and `stream` on `/v1/audio/translations`, are refused. A client
  that disconnects stops the decode.
