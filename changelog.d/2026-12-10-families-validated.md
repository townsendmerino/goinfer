- **Nine new model families, each validated against Hugging Face `transformers` on a released checkpoint.** Arcee AFM
  (`arcee`, checked on `arcee-ai/AFM-4.5B`), ERNIE 4.5 (`ernie4_5`, `baidu/ERNIE-4.5-0.3B-PT`), EXAONE 4.0 (`exaone4`,
  `LGAI-EXAONE/EXAONE-4.0-1.2B`), GLM-4 (`glm4`, `THUDM/GLM-4-9B-0414`), Granite-MoE (`granitemoe`,
  `ibm-granite/granite-3.1-1b-a400m-instruct`), OLMo 1 (`olmo`, `allenai/OLMo-1B-hf`), Olmo 2 (`olmo2`,
  `allenai/OLMo-2-0425-1B-Instruct`), StableLM-2 (`stablelm`, `stabilityai/stablelm-2-1_6b`) and StarCoder2
  (`starcoder2`, `bigcode/starcoder2-3b`). With goinfer at f32, next-token agreement with the reference is 100% on each
  and the lowest logit cosine is 0.999 or better (1.000 on seven of the nine; the records are under
  `testdata/parity/`). All nine load from safetensors and from GGUF. `docs/hardware-matrix.md` lists each as resident
  on CUDA and Metal, and all but StarCoder2 on WebGPU.
