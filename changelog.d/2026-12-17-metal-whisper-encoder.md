- **serve: the Whisper encoder runs on Metal.** With `--backend metal`, the audio encoder of a Whisper checkpoint, and of
  Voxtral, runs on the GPU in float32 (0.35 GB of weights for whisper-small). `whisper-small` transcribes the 73 LibriSpeech
  clips to the same texts as transformers, 73 of 73. Whisper's decoder stays on the CPU. An encoder over the Mac's memory
  budget stays on the CPU, and `--vision-device cpu` keeps it there too.
