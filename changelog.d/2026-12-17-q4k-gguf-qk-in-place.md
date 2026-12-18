- **A CPU q4k load of a Llama-family `.gguf` no longer copies `attn_q` and `attn_k` either.** With `DirectLoad`
  (`--direct-load`) and the backend named as `cpu`, the two projections stay in the order llama.cpp stores them, as slices
  of the file's mapping, and the model rotates adjacent pairs instead of half-split ones. Logits were bit-identical to the
  copied load's in every comparison made, the opt-in fast attention aside. A `.giw` or a session snapshot written from
  such a model is the same as before. GPU loads still copy the two.
