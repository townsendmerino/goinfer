- **serve: unload, shutdown, model-load, vision-tower, batch, job, halt and admin-socket fixes.** Unloading a base model
  while one of its `--adapter` entries served a request could hang the whole server; it no longer does. Shutdown no
  longer crashes before saving the `-session-dir` checkpoint when `-max-concurrent` is above 16 with batched decoding. A
  model loaded through `/admin/models/load` or the web UI now gets `-kv-idle-demote`, as startup models do, and a load
  that fails after its weights are in memory (for example under `-require-backend`) now frees them. `/health` keeps
  listing a model as draining until every unload of that name has finished. A Qwen2.5-VL vision tower that runs out of
  device memory now carries on on the CPU, as its message says, instead of failing that image and every later one.
  Five of these change what a client sees:
  - **Batch lines wait for a full queue.** A batch line that finds its model's queue full now waits for space instead of
    failing. Before: with the defaults, two 8-line batches submitted while one chat request ran ended with 8 lines failed
    as `rate_limit_error` ("queue full"). Now all 16 run. Cancelling the batch, a halt or shutdown still ends a waiting
    line.
  - **Queued jobs report `interrupted` after a crash.** A `/v1/jobs` job still queued when the server stopped now reads
    `"state": "interrupted"` after a restart, as a running one did. Before, it read `"pending"` forever.
  - **A cut-off last line no longer blocks startup.** A `-job-dir` journal whose last line was cut off by a crash now
    starts: the cut line is dropped with a message. Before, `serve` refused to start with `job journal: corrupt line`.
    A corrupt line anywhere else still refuses startup.
  - **The halt file wins over a resume.** While the `-halt-file` exists, an admin or signal resume is halted again within
    250 ms, as documented. Before, the server kept serving until the file was removed and created again.
  - **`-admin-socket` refuses a path that is in use.** It now refuses a path holding a file that is not a socket, or a
    socket another server still answers on, or one whose dial fails other than refused. Before, it deleted the file, or
    took the live socket over. A socket left by a server that died (its dial is refused) is still replaced.
