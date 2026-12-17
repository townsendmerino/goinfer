# multimodal test fixtures

- `tone440_16k_mono.mp3`: 0.5 s of a 440 Hz sine at half scale, 16 kHz mono, written by Python's `wave` module and
  encoded with LAME 3.101: `lame --quiet -t -m m -b 32 tone16k.wav tone440_16k_mono.mp3`.
- `tone440_44k_stereo.mp3`: the same tone at 44.1 kHz, both channels equal:
  `lame --quiet -t -m j -b 64 tone44k_st.wav tone440_44k_stereo.mp3`.

Go has no MP3 encoder, so these two are committed; the FLAC test inputs are built in-test with mewkiz/flac's encoder.
