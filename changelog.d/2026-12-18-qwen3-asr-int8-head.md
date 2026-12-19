- **Qwen3-ASR loads its output head at int8 by default on CUDA.** With its encoder on the card, the int4 head cost the CUDA decoder word
  errors that the int8 one does not. `--embed-int4` still picks int4, and no other model or backend changes.
