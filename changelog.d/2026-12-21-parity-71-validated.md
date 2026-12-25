- **68 of the 72 model families are now checked against a reference on released weights, and none is listed as experimental.**
  Of the other four, Kimi K2 runs through DeepSeek-V3's code, and Muse Glimmer, Nanbeige and SenseNova Loop match a reference
  on tiny random checkpoints only. Thirteen of the 68 are checked on a slice of the released model's layers.
  Added full-model `full-forward-oracle` parity gates on released checkpoints for `gpt_bigcode`
  (`bigcode/gpt_bigcode-santacoder`), `qwen` (`Qwen/Qwen-1_8B`), `llama-nsa` (`zen-E/NSA-1B`), and `helium`
  (`kyutai/helium-1-preview-2b`), each matching `refforward` float64 at `cosine=1.000000` and 8/8 greedy continuation
  tokens. Promoted `layer-slice` (a real-weight multi-layer slice covering every distinct mixer, FFN, and MoE block type
  plus embeddings, final norm, and `lm_head` when full-depth co-residency exceeds 62 GiB host capacity) to a T3
  validation method, validating `dots1`, `flint`, `glm`, `glm4_moe`, `hunyuan_v1_moe`, `inkling2_loop`, `llama4_text`,
  `minicpm5_moe`, `mixtral`, `olmoe`, `qwen3_vl_moe`, `qwen4_moe`, and `seed_oss`.
