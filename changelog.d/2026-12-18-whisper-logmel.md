- **The log-mel front end of Whisper, Voxtral and Qwen3-ASR is over 40 times as fast on a short clip and over 10 times on a full 30 s one**
  (Ryzen 9 5900XT), with the same bits out: it skips silent padding and the mel filters' zero weights, and uses up to eight cores.
