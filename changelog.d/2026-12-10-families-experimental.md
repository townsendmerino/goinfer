- **Fourteen more model families load as experimental: each matches its reference on a tiny purpose-built checkpoint,
  and none has been validated on a released one.** Aion 1.0 Instruct (`aion_instruct`), dots.llm1 (`dots1`), GLM-4 Chat
  (`glm`), Helium 1 (`helium`), Hunyuan-V1 Dense (`hunyuan_v1_dense`), Hunyuan-V1 MoE (`hunyuan_v1_moe`), LFM3 (`lfm3`,
  `lfm3_vl`), Llama-NSA / MoBA (`llama-nsa`), OLMoE (`olmoe`), Olmicro (`olmicro`), Qwen 1 (`qwen`), Qwen4-MoE
  (`qwen4_moe`, `qwen4_moe_text`), Seed-OSS (`seed_oss`) and StarCoder / GPTBigCode (`gpt_bigcode`: StarCoder 1,
  SantaCoder, SQLCoder). All load from safetensors; Hunyuan-V1 Dense and Seed-OSS also from GGUF.
  `docs/hardware-matrix.md` lists twelve as resident on CUDA and Metal, seven of those on WebGPU too, and Llama-NSA /
  MoBA and Qwen4-MoE as CPU only. Hunyuan-V1 Dense was also run against a released checkpoint,
  `tencent/Hunyuan-0.5B-Instruct`, and does not match it yet. `docs/what-parity-gated-means.md` says what a match on a
  tiny checkpoint does and does not show.
