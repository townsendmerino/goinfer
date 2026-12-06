- **serve: unload, shutdown, model-load and vision-tower fixes.** Unloading a base model while one of its `--adapter`
  entries served a request could hang the whole server; it no longer does. Shutdown no longer crashes before saving the
  `-session-dir` checkpoint when `-max-concurrent` is above 16 with batched decoding. A model loaded through
  `/admin/models/load` or the web UI now gets `-kv-idle-demote`, as startup models do, and a load that fails after its
  weights are in memory (for example under `-require-backend`) now frees them. `/health` keeps listing a model as
  draining until every unload of that name has finished. A Qwen2.5-VL vision tower that runs out of device memory now
  carries on on the CPU, as its message says, instead of failing that image and every later one.
