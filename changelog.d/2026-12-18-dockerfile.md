- **A `Dockerfile` for the CPU server.** It builds static `goinfer-serve` and `goinfer-chat`, runs as an unprivileged user, keeps
  pulled models in the `/models` volume and reports `/health` to Docker. `docs/server.md`, "Running in a container", has the
  commands. No image is published yet.
