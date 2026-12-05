- **Tests: three more tiny goldens come from refforward.** The scaled dense Gemma 4, tiny Gemma 4 vision-language text and
  tiny GLM-OCR text goldens are now refforward v0.17.0 (float64), not Hugging Face in float32, with the same argmax and
  greedy continuation. Their Python scripts now build checkpoints only (the GLM-OCR one keeps its two RoPE goldens).
