- **BitNet b1.58 2B (`bitnet`) runs on the CPU.** goinfer loads `microsoft/bitnet-b1.58-2B-4T`'s packed ternary
  safetensors and runs its int8 inputs, sub-norms and ReLU²-gated MLP. The checkpoint has one weight precision, so no
  `--quant` applies: naming one is refused, and a default is replaced with a note. CPU only, no `.giw` bundle, and the
  `i2_s` GGUF is not read. On the released weights the argmax matches transformers at 44 of 44 positions and a 24-token
  greedy continuation is identical.
