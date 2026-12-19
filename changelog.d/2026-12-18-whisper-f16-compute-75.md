- **Whisper large-v3-turbo and large-v3 run in float16 on compute 7.5 cards (RTX 20 series) too.** Under `--backend cuda` the encoder and the decoder keep and compute in float16 when the
  checkpoint's file stores float16, as these two do. On an RTX 2070 SUPER turbo transcribes about 1.9 times faster and takes 1.6 GB less device memory, and large-v3's decoder, which did not fit beside its
  encoder in 8 GB, now runs on the GPU. Word errors are unchanged for turbo, and for large-v3 one of 409 test transcripts differs, with fewer errors. whisper-small and Voxtral stay in float32 on these
  cards, and nothing changes on newer ones. The load line says `f16` or `f32` for each half.
