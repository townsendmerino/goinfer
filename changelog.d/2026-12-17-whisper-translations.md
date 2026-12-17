- **`POST /v1/audio/translations`: English text from speech in another language.** A Whisper `--model` now answers OpenAI's
  translation route as well as transcriptions, with Whisper's own translate task: the same `json`, `text`, `srt`, `vtt` and
  `verbose_json` formats (`"task": "translate"`), `prompt` and `temperature`. `language`, `stream` and
  `timestamp_granularities[]` are refused by name, as is an English-only checkpoint, which cannot translate. `GET /v1/models`
  lists `audio.translations` among a Whisper model's capabilities.
