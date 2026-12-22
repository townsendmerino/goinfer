- **CPU decode on x86 is faster at long contexts for models with 2, 4 or 8 query heads per key/value head, and long
  exact prompts are faster too; aikit is v2.3.3.** Those heads now read their shared keys and values once instead of
  once each, which 6 and 7 heads per group already did. On a Ryzen 9 5900XT at 12 threads, a token at 3,900 tokens of
  context takes 11% less time on Qwen3 1.7B, 9% less on Llama 3.2 1B and 10% less on Mellum 2.1 12B; at 512 tokens the
  first two take 3% less, and at 160 there is no difference. `GOINFER_ATTN_GROUPED=0` still restores the per-head
  path. The pin moves to `github.com/townsendmerino/aikit/v2 v2.3.3` in every module that requires it, which also
  takes 15-17% off a 2,048-token prompt with exact attention (`--cpu-exact-prefill`) on Qwen2.5-Coder 0.5B and 1.5B.
  aikit's int8 products over 512 or more prompt rows are faster as well, by 18-27% in kernel timings on that CPU.
  Outputs are bit-identical.
