- **Container image, onboarding docs and goinfer.dev site refresh:** `Dockerfile` now sets `CMD ["-web"]` so a zero-argument
  `docker run` with `GOINFER_API_KEY` boots straight into the web UI instead of exiting `2`. Updated `README.md`, `goinfer.dev`
  (`apps/site/`) and `docs/` so `go get github.com/townsendmerino/goinfer/infer@latest` and a self-contained `infer.Open` +
  `infer.GenerateStruct` program lead the library path, removed retired safetensors-pull and Qwen3-VL image gap notices on model
  pages, rendered `goinfer-serve-webgpu-*` as a download section with `checksums-webgpu.txt`, added `docs/integrations/codex.md`
  for `goinfer-serve connect codex`, and synced CUDA default expert-cache, direct `q4k` GGUF loading, Whisper GPU/MP3/FLAC, and
  Muse Glimmer tool-call coverage across the docs and site writeups.
