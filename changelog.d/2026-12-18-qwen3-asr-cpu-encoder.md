- **Qwen3-ASR's speech encoder uses every CPU core.** Several of its steps ran on one. Transcribing on a Ryzen 9 5900XT took 1.5x less time at the
  default settings and 1.8x less at `GOMAXPROCS=12`, with the same text out.
