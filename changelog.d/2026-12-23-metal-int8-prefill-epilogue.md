- **Metal prefill on int8 weights runs about 1% faster from 64 to 2,048 tokens.** Every prefill matrix kernel now writes its result
  straight from registers, as the int4 path already did, instead of through a scratch copy. Measured on Qwen2.5-Coder 0.5B and 1.5B
  (Apple M1 Pro 16 GB, in process, at least 9 of 10 interleaved pairs each); `q4k` gains under 1% and int4 is unchanged. Output is
  bit-identical.
