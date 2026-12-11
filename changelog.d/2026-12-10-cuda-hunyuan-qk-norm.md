- **Hunyuan on CUDA gave wrong output for any prompt of more than one token.** The batched prefill and the batched decode
  step applied the Q/K norm before RoPE, where `hunyuan_v1_dense` and `hunyuan_v1_moe` apply it after. One-token decode was
  already right. Both batched paths now apply it where the family does and match one-token decode bit for bit.
