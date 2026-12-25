- **A new model family, SenseNova Loop (`sensenova_loop`): SenseNova-Loop-9B-Preview.** A dense hybrid of Gated DeltaNet
  and full-attention layers, three to one, whose core layers run in a loop with their own cache state on each visit and
  two or four residual streams mixed by Sinkhorn-normalized hyper-connections. It loads from safetensors and runs on the
  CPU; WebGPU, CUDA and Metal decline it.
  Its logits match a reference forward pass on a tiny random checkpoint (the capability matrix's `full-oracle`); it has not
  been compared with a reference on the released weights.
