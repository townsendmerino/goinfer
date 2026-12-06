- **Weight bundles, GGUF metadata, LoRA adapters and saved sessions are checked more closely; some loads are now refused
  and four GGUF families' output changes.** Refused now, where they used to load wrongly or crash later:
  - an untied checkpoint whose `lm_head.weight` is present but unreadable (a wrong shape, say). It used to load with the
    input embedding standing in as its output head. A checkpoint with no `lm_head` still loads tied.
  - a PEFT adapter that sets `use_dora`, carries a tensor other than `lora_A`/`lora_B` (such as `lora_embedding_A`), or
    sets a non-empty `rank_pattern` or `alpha_pattern`. The error names the setting or tensor; PEFT's defaults still load.
  - a GGUF whose metadata holds a width too large for an integer, or a negative one (it used to panic at the first
    token), and an Inkling 2 loop model whose layer visits pass the layer ceiling.
  - a saved session whose sliding-window layers claim more or fewer positions than the session holds (it used to crash
    or continue from the wrong keys).

  Output changes:
  - a Llama 4 GGUF now attends in 8192-token chunks on its RoPE layers, as the safetensors load and llama.cpp do, so
    its output changes for prompts longer than 8192 tokens.
  - an Inkling 2 GGUF now reads `tokenizer.ggml.eos_token_id`, so a bare `.gguf` stops at EOS instead of running to
    `max_tokens`.
  - a Qwen3.5 / Qwen3.6 GGUF loaded with `int4mix` now quantizes its attention projections to int8, as the memory check
    already assumed, instead of keeping them at f32: output changes slightly and memory drops.
  - a `.giw` sidecar is rebuilt when a `generation_config.json` beside its GGUF changes, so a new stop id takes effect.

  Sidecar building: two processes building the same `.giw` sidecar no longer write into one temp file, and temp files
  left by a killed build are removed. A rebuild with a different LoRA adapter (or none) can no longer leave the
  previous adapter's record beside the new bundle. A split GGUF's whole size, not its first shard's, decides whether a
  new sidecar may skip its checksum.
