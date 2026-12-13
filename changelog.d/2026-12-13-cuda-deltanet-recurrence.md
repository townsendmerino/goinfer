- **CUDA decodes the Gated-DeltaNet models (Qwen3.5, 3.6 and 3.8, Qwen3-Next, Olmo Hybrid) faster, with the same
  output.** The recurrence reads its state through shared memory, once a token instead of twice, and runs 4.0 to 7.1
  times as fast at those models' state shapes. On an RTX 5060 Ti a decode step of Qwen3.5-0.8B takes 2.84 ms instead
  of 3.32 (1.17 times as fast), and of Qwen3.5-4B 8.51 ms instead of 9.09 (1.07 times), both at int4. Every logit
  compared is the same float as before.
