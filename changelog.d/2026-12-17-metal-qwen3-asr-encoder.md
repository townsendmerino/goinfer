- **serve: Qwen3-ASR's audio encoder runs its layer stack on Metal.** With `--backend metal`, the layers run on the GPU in
  float32 (0.69 GB of weights for Qwen3-ASR-0.6B, loaded on the first clip); the convolutional front end and the projector
  stay on the CPU. Against the CPU encoder the worst audio-token cosine is 0.999999996, and a test clip transcribes to the
  same tokens. Layers over the Mac's memory budget stay on the CPU, and `--vision-device cpu` keeps them there too.
