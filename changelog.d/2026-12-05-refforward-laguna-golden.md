- **Tests: the Laguna XS.2 golden comes from refforward.** It is now refforward v0.17.0 (float64), not Hugging Face in
  bfloat16, with the same argmax and greedy continuation. goinfer's logit cosine against it is 0.993895 (0.99884 against
  the old golden); the bar stays 0.99.
