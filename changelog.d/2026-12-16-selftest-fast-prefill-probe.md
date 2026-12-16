- **The CUDA startup self-test now reaches the fast prefill kernels.** Its longest prompt was 264 tokens, below the 512-token
  floor from which CUDA's batched prefill runs its fused attention and tensor-core projections, so the self-test checked only
  the exact kernels while a user's long prompts ran the fast ones. A fifth tiny checkpoint, a dense Llama with head dim 64, is
  now probed over a 512-token prompt on every GPU backend, and a test holds the longest probe at the floor. On the CPU side it
  adds about 0.1 s to the self-test's first load.
