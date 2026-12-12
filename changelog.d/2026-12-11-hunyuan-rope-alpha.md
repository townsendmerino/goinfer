- **Hunyuan-V1 Dense and Hunyuan-V1 MoE apply the rotary scaling their released configs set.** Every released
  `hunyuan_v1_dense` and `hunyuan_v1_moe` config carries a `dynamic` rotary scaling with an `alpha` (1000; 100000 in the
  Hunyuan-MT configs) that rescales the RoPE base to `rope_theta * alpha^(head_dim / (head_dim - 2))`. goinfer read the
  object and ignored `alpha`, so a released safetensors checkpoint loaded without an error and answered wrongly from the
  second token on, more so the longer the prompt. On `tencent/Hunyuan-0.5B-Instruct` in f32 on the CPU the logits now
  match Hugging Face `transformers` at every position of a 172-token prompt (worst cosine 1.000000, 172 of 172 next
  tokens; before the fix 0.329864 and 53 of 172), and Hunyuan-V1 Dense is validated on released weights. Hunyuan-V1 MoE
  gets the same fix and is checked on its tiny checkpoint only. A GGUF written by llama.cpp carries the rescaled base in
  `rope.freq_base` and loads as before.
