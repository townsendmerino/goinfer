# Fix 1: the towers' float32 matrix product in 128x128 tiles

The [profile](README.md)'s largest cause. Whisper small is **1.12 times** as fast end to end and large-v3-turbo **1.39 times**, with the same output.

**The change.** `backend/cuda/gemm_f32_wide.cu` computes a 128x128 tile of the result per block where the kernel before it computed 64x64. Each
row of weights and activations is read once per tile, so the reads halve. Every output is the same chain of fused multiply-adds in the
same order, so it has the same bits. `backend/cuda/internal/towers/tower_base.go:gemmWideTakes` keeps the old kernels where the tiles would be fewer
than about half the card's multiprocessors, or would compute more padding. Every CUDA tower that uses these helpers takes it, not only Whisper's.

## Kernel, ms ([`raw/fix1/kernel.txt`](raw/fix1/kernel.txt))

| rows x outputs x inputs | before | after | |
|---|---:|---:|---:|
| 1500 x 768 x 768 (small q, k, v, o) | 0.58 | 0.31 | 1.88x |
| 1500 x 3072 x 768 | 2.09 | 1.13 | 1.85x |
| 1500 x 1280 x 1280 (turbo q, k, v, o) | 1.39 | 0.70 | 1.98x |
| 1500 x 5120 x 1280 | 5.61 | 2.91 | 1.93x |

With few tiles it loses: 0.56x at 128 rows x 768 (6 tiles) and 0.97x at 256 x 1280 (20), against 1.22x at 512 x 768 (24), on 40 multiprocessors. The
shape rule is set between those.

## Served, against `main` at `cb552f03b` ([`served_ab.py`](served_ab.py), [`raw/fix1/served-ab.txt`](raw/fix1/served-ab.txt))

Ten pairs per model in the order A B B A, one session, a cold server per pass, 15 timed clips a pass (145 s of audio), 2026-12-18 08:07 to 08:18 PST.

| | before, s | after, s | ratio, median (range) | pairs faster | device MiB | host peak MiB, median |
|---|---:|---:|---:|---:|---:|---:|
| small | 6.53 | 5.85 | 1.116 (1.113 to 1.119) | 10 of 10 | 1,622 / 1,622 | 1,283 / 1,284 |
| large-v3-turbo | 14.50 | 10.47 | 1.386 (1.379 to 1.391) | 10 of 10 | 3,794 / 3,794 | 5,474 / 5,471 |

- **The same output:** tokens, segment times and average log-probabilities are equal on all 73 clips on both models, and on the 15 timed clips of every pass.
- **Host memory** moves by -12 to +9 MiB between the two passes of a pair, either way; the medians differ by 1 and 3 MiB. Loading the
  kernel costs under 0.4 MiB once the driver has compiled it. The first load on a machine compiles it, with a passing peak of about 33 MiB.
- **The kernel merged is not byte-for-byte the one timed here.** Two address expressions were rewritten afterwards for the source lint; the PTX has
  the same float instructions and differs only in a few integer address instructions outside the loop. The bit test and the kernel table above ran on the merged bytes.

## Gates

On the RTX 2070 SUPER: `TestWhisperCheckpoints_clipsOnDevice` (turbo, 73 of 73 texts and ids equal to transformers'), `TestTowerIdentity_cuda`,
`TestAudioEncoder_realMatchesCPU`, `TestWhisperDecoder_realMatchesCPU` and the tower package's other audio and Whisper tests pass. The f16 tensor-core
tests skip: they need compute 8.0. `TestTowerGEMMWide_bitsMatchNarrow` is the new one, and fails on a kernel that sums in the other order.
