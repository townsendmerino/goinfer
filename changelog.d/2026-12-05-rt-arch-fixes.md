- **Fixed: malformed model and drafter configs crashed or produced NaN output; Qwen3 ignored `rope_scaling`; speculative
  decoding emitted a token when asked for none.** A DFlash or DSpark drafter config without `num_attention_heads` now
  returns the loader's "bad dims" error instead of panicking, and an own-head DFlash drafter must state `vocab_size`, with
  every `d2t` entry mapping inside it. A Ministral 3 config with `llama_4_scaling_beta` but no
  `original_max_position_embeddings`, a Llama 4 config with attention-temperature tuning and a negative `floor_scale`, a
  Gemma 4 config whose `num_global_key_value_heads` does not divide the attention heads, an Inkling 2 loop whose passes
  exceed the layer ceiling, any config with a negative dimension, and any config with a head dimension (`head_dim`,
  `global_head_dim`, `qk_rope_head_dim` and the other per-head widths) over 1024 now fail to load with an error naming the
  field; the largest real head dimension is 512, so no released model is refused. A `model_type: "qwen3"` config with,
  for example, the YaRN block Qwen documents for long context (`{"rope_type": "yarn", "factor": 4.0,
  "original_max_position_embeddings": 32768}`) ran plain RoPE before and now applies it, as Qwen3-MoE already did, so such
  a model's output changes; an unknown scaling type is refused instead of ignored, and released Qwen3 configs, which carry
  no `rope_scaling`, are unchanged. `GenerateSpeculative`, `GenerateNgramSpeculative` and `GenerateGrammarSpeculative` with
  `maxTokens` 0 or below returned the first token and now return none, as `Generate` does; block speculative decoding
  still reads `maxTokens <= 0` as no limit.
