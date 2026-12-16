- **Whisper's decoder runs on the GPU under `--backend cuda`.** It was the CPU's, with only the encoder on the card. It stays on the CPU if the
  weights, or the buffers of the largest request, do not fit when the model loads.
