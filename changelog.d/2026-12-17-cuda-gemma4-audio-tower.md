- **serve: Gemma 4 E2B and E4B audio runs its conformer blocks on CUDA.** With `--backend cuda`, the audio tower's twelve blocks
  run on the GPU in float32 (1.16 GB of weights, loaded with the tower on the first clip) instead of the CPU, matching the CPU
  tower at soft-token cosine 1.000000000 on the real checkpoints and transcribing a test clip to the same tokens. A card that
  cannot hold the weights keeps the CPU tower, and `--vision-device cpu` keeps it there too.
