- **Weight bundles, GGUF metadata and saved sessions are checked more closely.** A saved session whose sliding-window
  layers claim more (or fewer) positions than the session holds is refused instead of crashing or continuing from the
  wrong keys. A GGUF whose metadata holds a width too large for an integer, or a negative one, is refused at load
  instead of panicking at the first token, and an Inkling 2 loop model's layer visits are bounded. Two processes
  building the same `.giw` sidecar no longer write into one temp file, and temp files left by a killed build are
  removed. A sidecar is rebuilt when a `generation_config.json` beside its GGUF changes, so a new stop id takes effect.
  A rebuild with a different LoRA adapter (or none) can no longer leave the previous adapter's record beside the new
  bundle. A split GGUF's whole size, not its first shard's, decides whether a new sidecar may skip its checksum.
