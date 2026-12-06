- **Weight bundles, GGUF metadata, LoRA adapters and saved sessions are checked more closely; some loads are now refused
  and five GGUF families' output changes.** Refused now, where they used to load wrongly or crash later:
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
  - a Gemma 3 4B, 12B or 27B GGUF now reads `gemma3.rope.scaling.type` and `.factor` (linear, 8) and scales its global
    layers' RoPE, as llama.cpp and the safetensors load do, so its output changes. The 270m and 1B GGUFs carry no such
    keys and are unchanged.
  - a `.giw` sidecar is rebuilt when a `generation_config.json` beside its GGUF changes, so a new stop id takes effect.

  A `.giw` sidecar stores the resolved model config and the quantized weights, so the Llama 4 chunking, the Inkling 2
  EOS id, the Qwen3.5 / Qwen3.6 int4mix precision and the Gemma 3 GGUF scaling reach a sidecar an earlier version built
  only once it is rebuilt: delete it, and the next load builds it again. A saved session (`-session-dir`) of a model whose
  output changes here (Gemma 3 4B and larger, Qwen3 with `rope_scaling`, a Llama 4 GGUF past 8192 tokens) holds keys
  computed the old way and loads without complaint; delete those models' saved sessions after upgrading.

  Sidecar building: two processes building the same `.giw` sidecar no longer write into one temp file, even in two
  containers whose servers share a pid, and a temp file left by a killed build is removed. That cleanup reads process
  ids on its own host only, so a build still running in another container or on another host can have its temp file
  removed; that build then fails at publish and publishes nothing. A rebuild with a different LoRA adapter (or none) can no longer leave the
  previous adapter's record beside the new bundle. A split GGUF's whole size, not its first shard's, decides whether a
  new sidecar may skip its checksum.
