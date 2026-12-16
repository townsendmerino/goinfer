- **Whisper's decoder runs on the GPU under `--backend cuda`.** It was the CPU's, with only the encoder on the card. Float32, like
  the encoder; large-v3-turbo's takes 0.8 GB, and stays on the CPU if that does not fit. On an RTX 3050 a token goes from 16.4 ms to 4.1 and
  a 151 s clip sent to the server from 15.1 s to 9.0, with the same text and segment times as the decoder on the CPU.
