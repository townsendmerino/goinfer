- **Whisper large-v3 and distil-large-v3 are checked against transformers.** `openai/whisper-large-v3` and
  `distil-whisper/distil-large-v3` each transcribe the 73 LibriSpeech test clips byte-equal to transformers in float32 on the
  CPU (4.00% and 5.57% word error rate, the same on both sides).
