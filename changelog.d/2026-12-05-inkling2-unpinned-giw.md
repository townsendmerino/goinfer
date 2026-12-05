- **`--moe-experts-unpinned` on Inkling 2 uploads straight from the `.giw` sidecar.** An Inkling-2-Mini load from its sidecar no
  longer writes a packed-experts file beside the model: the expert slots copy from the sidecar's own mapping, and the GPU puts each
  filled slot's int4 words in its nibble order. On an RTX 2070 SUPER (38 slots) against the packed file: load 2.7 s instead of 52 to
  236 s, file-backed memory 13.9 GB instead of 28.0 GB, no 13.8 GB file on disk, the same greedy tokens, and decode 12.35 instead of
  13.12 tok/s (0.94x). A direct load, and every other family, still use the packed file.
