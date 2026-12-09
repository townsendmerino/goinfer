# AVX-512 VNNI tiles for batched W4A8: an aikit patch

This directory carries a patch for `github.com/townsendmerino/aikit` and the tools that measured it. It is here because
the kernels live in aikit and the session that wrote the patch could not push there. The branch is a carrier, not a
change to goinfer: nothing in it is meant to merge.

## What the patch changes

On an AVX-512 VNNI core, a batched int4 projection (`--quant int4`, the default; M rows at prefill) ran aikit's M=1
kernel, `dotW4A8FoldAVX512VNNI`, once per output. The batched tile declined on such a core, for a correct reason: it is
built on the AVX2 fold, whose f32 summation order differs from the VNNI fold's, so using it would have made a result
depend on M. The per-row kernel is bound by a single FMA chain, so the default build was 1.56x slower at a 512-token
int4 prefill than the same build forced down to AVX2 (`-tags aikit_noavx512`) on the host below.

The patch adds a tile built on the VNNI fold itself (`w4a8TileRowsVNNI`): sixteen activation rows as eight ZMM row
pairs read from a packed tile, an eight-row YMM tile for a remainder, and weight rows taken in 256 KB blocks. Every
output is bit-identical to the per-row kernel's, so prefill, decode and speculative verify still agree.

## Apply and check

```bash
git -C ../aikit checkout -b vnni-w4a8-tiles v2.1.0
```

```bash
git -C ../aikit am < handoff/aikit-vnni-w4a8-tiles/0001-linalg-avx512-vnni-tiles-for-batched-w4a8.patch
```

```bash
cd ../aikit && GOWORK=off go test ./linalg/ && go run -C tools ./preflight
```

The gates only bite on an AVX-512 VNNI core; elsewhere the new tests skip. On the host below the `linalg` suite passed
on the default build and under `aikit_noavx512` and `aikit_noavx2`, and preflight ended `VERDICT: PASS — 12/12 clean`.
With a `go.work` that uses the patched aikit, goinfer's `TestMatmulInt4_MConsistent` (cpuengine) passed, and of the
decoder's prefill and speculative tests 64 passed and 18 skipped, all but one of those for a real checkpoint or an
opt-in variable the host did not have. So no speculative-verify run on a real model has exercised the patch yet.

## Measured

One host: a 4-vCPU Intel Xeon (Emerald Rapids, AVX-512 VNNI) cloud VM on a shared machine, Go 1.27, CPU backend, int4.
The checkpoints are random weights with Qwen2.5 dimensions (`repro/mk_qwen2_synth.py`), because the host could not
download a real one. Each arm is the faster of two repetitions in one process, arms interleaved A B B A; the raw lines
are in `repro/results/`. The logits hash (FNV-64a over the float32 bits) was equal in every run of every row.

| checkpoint shape | prompt tokens | pairs | aikit v2.1.0 | patched | median of pair ratios | pairs faster |
|---|---|---|---|---|---|---|
| 0.5B | 512 | 10 | 3.00-3.97 s | 1.20-1.57 s | 2.51x | 10 of 10 |
| 1.5B | 512 | 4 | 9.95-10.68 s | 3.55-3.91 s | 2.81x | 4 of 4 |
| 0.5B | 64 | 6 | 401-528 ms | 151-205 ms | 2.63x | 6 of 6 |
| 0.5B | 12 | 6 | 79-128 ms | 55-65 ms | 1.43x | 6 of 6 |

A single un-interleaved pair at 2048 tokens (0.5B shape) read 15.3-16.0 s against 7.0-7.6 s. The serial kernel span at
M=512 measured 3.2-3.6x the per-row span across the projection shapes of both models.

These are not `docs/benchmarks.md` rows: a shared cloud host, random weights, no peer.

## What this does not show

- **An AVX2-only core runs the code it ran before.** That includes a Ryzen 9 5900XT and a Ryzen 7 3700X.
- **No AMD Zen 4/5 core and no Cascade Lake or Ice Lake core was measured.** The sixteen-row kernel uses 512-bit FMA,
  and on the older Intel cores its frequency licence may take back part of the gain.
- **Batched int8 (`int8int8`) is unchanged:** aikit's `w8a8TileRect` still declines on a VNNI core.
- **Attention has no AVX-512 path.** After the patch the f32 attention products and softmax are 44% of a 2048-token
  prefill's CPU time on this host (20% at 512 tokens), so they are the next item there.

## Reproduce

```bash
python3 handoff/aikit-vnni-w4a8-tiles/repro/mk_qwen2_synth.py /path/to/qwen2-05b-synth 0.5b
```

```bash
cp handoff/aikit-vnni-w4a8-tiles/repro/prefill_timing_test.go.txt decoder/zz_prefill_timing_test.go
```

Build `go test -c -o before.test ./decoder/` with the released aikit and `after.test` with a `go.work` that uses the
patched one, then from `decoder/`:

```bash
../handoff/aikit-vnni-w4a8-tiles/repro/abba.sh /path/to/qwen2-05b-synth int4 512 10 ./before.test ./after.test
```
