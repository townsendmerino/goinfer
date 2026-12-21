- **All 71 registered model families are now validated against released weights (`71/71` validated, zero experimental).**
  Added full-model `full-forward-oracle` parity gates on released checkpoints for `gpt_bigcode`
  (`bigcode/gpt_bigcode-santacoder`), `qwen` (`Qwen/Qwen-1_8B`), `llama-nsa` (`zen-E/NSA-1B`), and `helium`
  (`kyutai/helium-1-preview-2b`), each matching `refforward` float64 at `cosine=1.000000` and 8/8 greedy continuation
  tokens. Promoted `layer-slice` (a real-weight multi-layer slice covering every distinct mixer, FFN, and MoE block type
  plus embeddings, final norm, and `lm_head` when full-depth co-residency exceeds 62 GiB host capacity) to a T3
  validation method, validating `dots1`, `flint`, `glm`, `glm4_moe`, `hunyuan_v1_moe`, `inkling2_loop`, `llama4_text`,
  `minicpm5_moe`, `mixtral`, `olmoe`, `qwen3_vl_moe`, `qwen4_moe`, and `seed_oss`.
