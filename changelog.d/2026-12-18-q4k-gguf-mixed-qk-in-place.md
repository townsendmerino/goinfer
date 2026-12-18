- **A CPU q4k load keeps q and k in place for a Llama-family `.gguf` of mixed types too.** One `Q8_0` (or other non-K-quant) `attn_q`
  or `attn_k` used to make the load copy every layer's. Now the `Q4_K`, `Q5_K` and `Q6_K` ones stay slices of the file's mapping,
  and only the odd one is converted, to int8. Logits were bit-identical to the copying load's. `Q8_0` tensors are still converted
  to int8: no CPU kernel reads their blocks directly yet.
