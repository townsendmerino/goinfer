- **Voice activity detection before Whisper: `chunking_strategy` on `POST /v1/audio/transcriptions`.** OpenAI's field is
  now accepted: `"auto"`, or `{"type": "server_vad", "threshold", "prefix_padding_ms", "silence_duration_ms"}`, runs
  Silero VAD v5 (MIT, ported to pure Go, its 1 MB of weights embedded) over the clip and transcribes only the speech it
  finds, every time mapped back to the clip's. It removes the text Whisper invents over a long quiet stretch that the
  existing silence guard lets through. Unset, nothing changes: the whole clip is transcribed as before.
