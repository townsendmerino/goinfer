- **`chunking_strategy` no longer loses speech after a long pause.** With voice activity detection on, two stretches of
  speech a long pause apart were joined into one Whisper window, and when the model stopped after the first, the second was
  never transcribed. Now 2 s or more of cut pause starts a new window. The language is still detected once, and the prompt
  and earlier text still carry over. `seek` in `verbose_json` is now the position in the clip, not in the joined speech.
  Without `chunking_strategy` nothing changes.
