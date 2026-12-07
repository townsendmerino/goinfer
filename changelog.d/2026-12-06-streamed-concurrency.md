- **`goinfer-serve --stream-weights` now runs `--max-concurrent` generations at once.** A model streaming its weights
  (a dense model's layers, or a MoE's experts in either `--moe-pager` mode) used to answer one request at a time; each
  reply is still byte-identical to serving it alone. Several generations keep more of the model's file mapped than
  `--weight-cache`, up to the whole `.giw`; `--max-concurrent 1` keeps the old cap (`docs/server.md`).
