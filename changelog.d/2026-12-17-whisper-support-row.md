- **The images-and-audio support table has a Whisper row.** The README's and `docs/multimodal.md`'s table now say where
  Whisper's encoder and decoder run on each backend (both on the GPU under `--backend cuda`, the CPU elsewhere), computed
  from the build's Whisper device registrations like the other rows, so the table changes when a backend gains or drops one.
