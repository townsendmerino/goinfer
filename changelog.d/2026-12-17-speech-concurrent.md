- **`--speech-concurrent N`: several transcriptions per Whisper model.** On the CPU, one Whisper model can run N
  transcriptions and translations at once, each costing about 240 MB more for whisper-small. The default stays 1, today's
  behaviour; a Whisper on a GPU always runs one. Four more requests may wait, and past that a request gets a 429.
