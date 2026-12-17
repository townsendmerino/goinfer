- **Audio: MP3 and FLAC input; M4A, Ogg and WebM refused by name.** `/v1/audio/transcriptions`, chat `input_audio` parts
  and `/v1/embeddings` audio now take MP3 and FLAC (16- or 24-bit, any channel count) as well as 16-bit PCM WAV, sniffed
  from the bytes. `input_audio`'s `format` may be `wav`, `mp3` or `flac`. A clip's length is read from its headers
  (WAV data chunk, FLAC STREAMINFO, MP3 frame headers) and checked against the route's existing limit before anything is
  decoded. M4A/AAC, Ogg (Opus, Vorbis) and WebM/Matroska are a 400 naming the format with an `ffmpeg` line to convert it.
  `/v1/embeddings` audio is now averaged to mono and resampled to 16 kHz like the other routes, where it refused any WAV
  but 16 kHz mono. New dependencies: `github.com/hajimehoshi/go-mp3` v0.3.4 (Apache-2.0) and `github.com/mewkiz/flac`
  v1.0.14 (Unlicense).
