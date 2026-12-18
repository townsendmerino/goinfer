- **A Phi-3 or Phi-4 GGUF at int4 on the CPU holds one copy of its attention and gate/up weights.** On a CPU that uses
  the row4 int4 layout, a direct load of such a file kept the q, k, v, gate and up projections twice, in the file order
  and in row4; it now keeps row4 alone, as every other family's load does, with bit-identical output.
