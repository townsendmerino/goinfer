- **Weight bundles, GGUF metadata and saved sessions are checked more closely.** A saved session whose sliding-window
  layers claim more (or fewer) positions than the session holds is refused instead of crashing or continuing from the
  wrong keys. A GGUF whose metadata holds a width too large for an integer, or a negative one, is refused at load
  instead of panicking at the first token, and an Inkling 2 loop model's layer visits are bounded. Two processes
  building the same `.giw` sidecar no longer write into one temp file, and temp files left by a killed build are
  removed. A sidecar is rebuilt when a `generation_config.json` beside its GGUF changes, so a new stop id takes effect.
  A rebuild with a different LoRA adapter (or none) can no longer leave the previous adapter's record beside the new
  bundle. A split GGUF's whole size, not its first shard's, decides whether a new sidecar may skip its checksum.
- **Some loads that used to succeed wrongly are now refused, and four GGUF families' output changes.** An untied
  checkpoint whose `lm_head.weight` is present but unreadable (a wrong shape, say) used to load with the input embedding
  standing in as its output head; it is now refused with an error naming `lm_head.weight`. A checkpoint with no
  `lm_head` still loads tied. A PEFT adapter that sets `use_dora`, carries a tensor other than `lora_A`/`lora_B` (such
  as `lora_embedding_A`), or sets a non-empty `rank_pattern` or `alpha_pattern` used to load and merge wrongly; it is
  now refused, naming the setting or tensor. PEFT's defaults (empty patterns) still load. A Llama 4 GGUF now attends in
  8192-token chunks on its RoPE layers, as the safetensors load and llama.cpp do, so its output changes for prompts
  longer than 8192 tokens. An Inkling 2 GGUF now reads `tokenizer.ggml.eos_token_id`, so a bare `.gguf` stops at EOS
  instead of running to `max_tokens`. A Qwen3.5 / Qwen3.6 GGUF loaded with `int4mix` now quantizes its attention
  projections to int8, as the memory check already assumed, instead of keeping them at f32: output changes slightly and
  memory drops.
