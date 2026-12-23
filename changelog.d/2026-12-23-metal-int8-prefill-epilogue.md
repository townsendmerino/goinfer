- **Metal prefill on int8 weights runs about 1% faster at 64 and 512 tokens.** Every prefill matrix kernel now writes its result
  straight from registers, as the int4 path already did, instead of through a scratch copy. Measured on Qwen2.5-Coder 0.5B and 1.5B
  (Apple M1 Pro 16 GB, in process, 10 of 10 interleaved pairs each); int4 and `q4k` prefill do not change speed. Output is
  bit-identical.
