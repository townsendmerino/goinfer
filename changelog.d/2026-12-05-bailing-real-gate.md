- **Bailing Hybrid (Ling 3.0) is now validated on a released checkpoint.** A new gate compares an int8 load of
  Ling-3.0-tiny with a float64 reference (refforward) on one short prompt, on the CPU: same next token, logit cosine
  0.992951, and the same six-token greedy continuation. No GPU run.
