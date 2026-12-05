- **Tests: five more released-checkpoint goldens come from refforward.** The Nemotron-Nano-9B-v2, Qwen3-30B-A3B,
  Qwen3.8-27B, Laguna XS.2 and Nemotron-3-Nano-30B text goldens are now refforward (v0.16.0 and v0.17.0, float64), not
  Hugging Face in bfloat16. Each has the same argmax and greedy continuation as the one it replaces. Test bars are unchanged.
