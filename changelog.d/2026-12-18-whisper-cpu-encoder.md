- **The Whisper encoder's norms, biases and attention copies use every CPU core.** They ran on one. On a Ryzen 9 5900XT, large-v3-turbo transcribes 1.5x
  faster on the CPU at the default settings, and Whisper small gains 3%, with the same text out. Voxtral's encoder has the same change.
