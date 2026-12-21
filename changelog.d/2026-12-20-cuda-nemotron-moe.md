- **Nemotron 3 Nano runs resident on CUDA.** CUDA declined the MoE block of Nemotron 3 Nano and 3.5 Lightning (non-gated
  relu² experts with an ungated shared expert) and ran the model on the CPU. It now runs it on the card, with every expert
  resident or through `--moe-cache-experts`. Nemotron-H MoE on Metal still runs on the CPU. The fit guard now prices the
  expert cache's pinned host copy of a Nemotron MoE model by its MoE layers and two matrices per expert: it had counted every
  layer with three, and refused Nemotron 3 Nano 30B-A3B on a 62 GiB machine for a 52 GiB copy that is 15 GiB. On an RTX 2070
  SUPER (8 GB), Nemotron 3 Nano 30B-A3B Q4_K_M loads with the expert cache (39 slots a layer, 6.7 GiB of VRAM), and its
  greedy replies to two prompts match the CPU's token for token.
