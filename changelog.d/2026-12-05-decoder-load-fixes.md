- **Model loading refuses malformed inputs it used to accept, and reads a few config values more carefully.**
  `LoadGGUFBytes` and `NewModelWithOptions` now return an error, as `Load` does, for an unknown backend name (the model
  they returned crashed on its first request), for `RequireBackend` on a backend that built no resident runner (the model
  ran on the CPU instead), and, for `LoadGGUFBytes`, for a LoRA adapter (it was silently not applied). Loading compute-time
  LoRA adapters from several goroutines at once no longer loses some of them. A Gemma 4 config whose
  `num_kv_shared_layers` leaves a layer with no layer to share keys and values with, or whose `partial_rotary_factor` is
  above 1, is refused at load instead of crashing; a Gemma 4 `per_layer_config` with a zero or negative `head_dim` or
  `num_key_value_heads` is refused on every load instead of on some; and a Nemotron-H MoE config with `n_group` above 1 and
  `topk_group` missing or out of range is refused instead of routing every token to no expert. Three config readings
  change what a config resolves to: a top-level `null` no longer clears a value set in the nested `text_config`; a `null`
  inside an `eos_token_id` list is skipped instead of becoming stop token 0; and a non-finite sampling value in
  `generation_config.json` (`Infinity`, `-Infinity`, `NaN`) is treated as absent instead of becoming a recommended
  temperature or penalty of 1.8e308. No config.json or generation_config.json among the checkpoints checked, nor any
  fixture in this repository, resolves differently.
