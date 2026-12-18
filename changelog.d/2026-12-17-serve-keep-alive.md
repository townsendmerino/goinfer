- **`goinfer-serve --keep-alive 10m` unloads an idle model and loads it again on the next request.** The model's memory is freed
  once no request has used it for that long; it stays in `/v1/models`, marked `"dormant": true`, and a request for it waits for
  the reload. A chat request's `keep_alive` (`"5m"`, or seconds) sets the time for that model. Off by default. See
  `docs/server.md`.
