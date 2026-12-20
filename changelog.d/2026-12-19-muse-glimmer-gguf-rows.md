- **A Muse Glimmer GGUF now loads with its query and key rows in the right order.** llama.cpp's converter stores them
  interleaved and goinfer read them as stored, so the layers that rotate positions computed wrong attention: short prompts
  still read as fluent text. Safetensors loads were not affected. Muse Glimmer has not been in a release; a `.giw` sidecar
  that an earlier build of `main` wrote from such a GGUF holds the wrong rows and should be deleted.
