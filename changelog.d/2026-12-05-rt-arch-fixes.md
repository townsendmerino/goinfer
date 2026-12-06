- **Malformed model and drafter configs are refused instead of crashing or producing NaN output.** A DFlash or DSpark
  drafter config without `num_attention_heads` returns the loader's "bad dims" error instead of panicking; an own-head
  DFlash drafter must state `vocab_size`, and every `d2t` entry must map inside it. A Ministral 3 config with
  `llama_4_scaling_beta` but no `original_max_position_embeddings`, a Llama 4 config with attention-temperature tuning and
  a negative `floor_scale`, a Gemma 4 config whose `num_global_key_value_heads` does not divide the attention heads, an
  Inkling 2 loop whose passes exceed the layer ceiling, and any config with a negative dimension now fail to load with an
  error naming the field.
