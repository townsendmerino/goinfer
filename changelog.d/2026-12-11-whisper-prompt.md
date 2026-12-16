- **`POST /v1/audio/transcriptions` takes `prompt`.** The text goes before the clip's first window and then counts as earlier text, as transformers'
  `prompt_ids` does with `prompt_condition_type="first-segment"`; it used to be refused with a 400.
