- **Qwen3-ASR and Voxtral write their transcripts on the GPU.** With the decoder resident (`--backend cuda`), an audio turn on
  `/v1/chat/completions` or `/v1/responses` now prefills and decodes there; before, it ran on the CPU whatever `--backend` said.
  A clip sent again at the same place in the prompt is read from the KV. The server logs which side ran: `audio: decoded N
  tokens on the resident path (prefill resident)`. Metal and WebGPU take the same path, checked on tiny fixtures only. The GPU
  context now bounds a clip plus its transcript, so a long clip under a small `--ctx` can finish with `length`.
