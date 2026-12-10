- **Hunyuan on Metal gave wrong output.** The Q/K norm ran before the rotary embedding instead of after it on the
  batched step, which runs every Hunyuan prompt (dense by default, MoE under `--moe-step`) and concurrent requests, and
  on a paged Hunyuan MoE (`--moe-cache-slots`). Single-token decode on a fully resident model was right.
