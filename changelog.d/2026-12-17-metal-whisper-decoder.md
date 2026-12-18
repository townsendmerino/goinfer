- **serve: Whisper's decoder runs on Metal.** With `--backend metal`, a Whisper checkpoint's decoder joins its encoder on the
  GPU in float32. A decoder over the Mac's memory budget stays on the CPU, and `--vision-device cpu` keeps both halves there.
