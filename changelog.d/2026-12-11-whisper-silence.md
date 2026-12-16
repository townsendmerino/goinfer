- **serve: transcription writes no text for silence.** Whisper invents speech on silent audio at a confident score, so neither
  reference threshold skips it. A window whose audio holds no sound is now skipped before the encoder, and no segment is timed after
  the clip's end. `TranscribeOptions.SkipSilence`; off by default, where transcription still follows transformers token for token.
