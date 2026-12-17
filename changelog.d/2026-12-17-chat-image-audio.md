- **`goinfer-chat --image` works on every vision family, and the new `goinfer-chat --audio` takes a WAV clip.**
  `--image` was GLM-OCR only. It now takes any checkpoint directory goinfer-serve takes images for (Gemma 3, Gemma 4,
  Qwen2.5-VL, Qwen3.5/3.6, Qwen3-VL, GLM-OCR, Pixtral, LFM2-VL). `--audio <file.wav>` answers about a clip on Gemma 4
  E2B/E4B, Qwen3-ASR and Voxtral; with no `-p`, it transcribes. Both go through the same tower loader, prompt assembly
  and generator as the server. GLM-OCR keeps its text-recognition default and `--schema` extraction. A model without the
  tower is refused before it loads, with the families the flag takes. With no `-p`, another vision family is asked to
  describe the image. Unless given, `--temp` defaults to 0 and `--max` to 2048 for both flags.
