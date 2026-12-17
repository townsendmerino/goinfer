- **Word timestamps on `POST /v1/audio/transcriptions`.** `timestamp_granularities[]=word` with `response_format=verbose_json`
  now returns OpenAI's `words: [{word, start, end}]`, timed from the checkpoint's alignment heads as transformers'
  `return_token_timestamps` does (cross-attention, median filter, dynamic time warping, punctuation merged into its word),
  over long-form clips too. Asking for `word` alone leaves out `segments`, as OpenAI's example does; ask for both to get
  both. A word timing costs one extra decoder pass a 30 s window on the CPU; a checkpoint with no `alignment_heads` refuses
  `word`.
