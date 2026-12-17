- **Whisper large-v3-turbo is checked against transformers, and a checkpoint's own `language` is used when a request names none.**
  `openai/whisper-large-v3-turbo` transcribes the 73 LibriSpeech test clips byte-equal to transformers in float32 (3.91% word error
  rate on both sides), on the CPU and with the encoder and decoder on CUDA. A checkpoint whose `generation_config.json` sets a
  `language`, as distil-large-v3's sets English, now uses it for a request without `language`, as transformers does, instead of detecting one.
