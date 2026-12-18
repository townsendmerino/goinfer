- **The CUDA backend cross-compiles for `windows/amd64`.** `CGO_ENABLED=0 go build -tags cuda ./cmd/serve ./cmd/chat` in
  `backend/cuda` builds with `GOOS=windows`, loading `nvcuda.dll`, and CI keeps it compiling. It has not been run on a
  Windows machine with an NVIDIA GPU, and the released Windows binaries are unchanged (CPU). `-moe-experts-unpinned` is
  Linux-only where it needs a packed-experts file.
