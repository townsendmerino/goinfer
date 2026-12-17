- **`/v1/responses` takes audio.** An `input_audio` content part goes through the same audio path as chat completions'
  `input_audio`, on Gemma 4 E2B/E4B, Qwen3-ASR and Voxtral, with the same refusals (a model with no audio tower, a
  format other than WAV). Both shapes OpenAI documents are read: `input_audio: {data, format}` and a flat `audio_url`
  base64 `data:` URI with an optional `format`. An `input_audio` by `file_id` is refused, as `input_image` by `file_id`
  is. Before, the part was dropped and the model answered the text alone.
