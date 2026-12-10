# The CPU computes a MoE layer's missed experts (`--moe-cpu-misses`), 2026-12-10

With `--moe-cache-experts` on CUDA, a routed expert that is not in the VRAM expert cache has to be copied from page-locked
host memory before the card can run it. With `--moe-cpu-misses` the host CPU computes that expert instead, from the same
page-locked bytes, while its copy into the cache runs behind. The card computes the hits and adds the CPU's weighted sum.

**Box:** RTX 2070 SUPER, 8 GB, 16 cores. **Model:** Qwen3.6-35B-A3B int4 (`.giw`, read from local NVMe), 56 expert slots a
layer, top-8 of 256 experts, 40 layers. About 70 of the 320 routed experts of a token miss.

## How the design got here

The first projection of the gain said 1.40x. A later replay of one recorded decode's routing put it at 1.10x, under the
1.15x floor set for building it, and the design was dropped. It was
reopened the same day: the floor was a bar for the investment, while a lossless opt-in merges at a median of 1.05x with at
least 9 of 10 timed pairs faster. The prototype was built and the timed A/B below decides.

An earlier attempt (`docs/completed/task-l01-hybrid-moe-cpu-gpu.md`) failed because a miss was not admitted to the cache,
which emptied it. Here every miss is still admitted and copied in.

## Registered question and gates (before any timing)

**Question.** Is decode with the CPU computing the misses faster than the overlap path by the merge bar?

**Instrument** (`TestMoECPUMissesAB`). One process, one loaded model. Both arms are fed the same token ids (a greedy
continuation recorded with the path off). One discarded warm-up per arm, then 10 pairs of 128 tokens in ABBA order. Wall
clock around the decode steps. Timing lock held; a 1-minute load above 8 at the start voids the run.

**Speed bar.** Median of (off time / on time) over the pairs >= 1.05, and the on arm faster in at least 9 of 10 pairs.

**Fidelity** (the output is not bit-identical: the CPU's experts are added as one sum, in float32, on the host).
- F1, on a tiny MoE: every position's logits within relative L2 1e-4 of the card's, greedy tokens equal
  (`TestMoECPUMisses_tinyMatchesTheCard`).
- F2, on the 35B: over 256 teacher-forced positions, the greedy token equal at >= 99% and the median relative L2 of the
  logits <= 0.01.

**Stopping rule.** One run; a void run is repeated once. **Outcomes.** Speed and fidelity met: merge as an opt-in. Speed
below the bar: report and close. Fidelity missed: find the cause before any speed claim.

**Not claimed:** other hosts (fewer or slower cores), other models, or served throughput under load.

## Run 1: speed met, F2 failed

Binary at `68afd79c5` (`merge-ab-run1.log`). Card 22.784 ms a token, CPU misses 18.398; median ratio 1.238, faster in 10
of 10. F2 failed: greedy token equal at 249 of 256 positions (97.3%), median relative L2 0.083.

## Amendment 1 (after run 1, before run 2): F2 replaced

**This bar was changed after data had been seen.** F2 could not be met by any change that is not bit-identical:

- The card's own path against itself with each input element moved one unit in the last place gives logits relative L2
  median 0.074, max 0.133 (`debug1.log`, `debug2.log`). The CPU path against the card gave 0.073. The card path unchanged
  against itself gives exactly 0. With int8 activation quantization, the first code that crosses a rounding boundary moves
  the logits by several percent.
- One step from identical state with every expert on the CPU: layers 0 to 18 (152 expert computations) agree to 7.4e-7;
  layer 19 parts by 6.5e-3 with the same routed experts.

The new bar, replacing F2 (F1 and the speed bar unchanged):
- **F2'.** Over the same 256 positions, with a null arm (the card path, inputs moved one ulp, fixed seed): the CPU arm's
  median relative L2 is at most 1.25x the null arm's, and its greedy token equals the card's at no fewer than the null
  arm's count minus 8.
- **F3** (`TestMoECPUMissesStep`). At 8 positions, one decode step from identical state in both arms, the CPU arm with an
  empty expert cache: every layer agrees within 1e-5 until the first layer whose quantized MoE input differs. A layer that
  parts with an identical quantized input fails the gate.

## Run 2: speed and F2' met, F3 missed

Binary at `8eeca43c4` (`merge-ab-run2.log`).

| | card | CPU misses | null arm |
|---|---|---|---|
| ms a token | 22.788 | 18.439 | |
| greedy equal to the card, of 256 | | 244 | 249 |
| logits relative L2, median / max | | 0.0854 / 0.176 | 0.0847 / 0.237 |

Speed: median ratio **1.236**, faster in **10 of 10** pairs. F2': met (0.0854 <= 1.25 x 0.0847; 244 >= 249 - 8).

F3: **missed** at position 16, where layer 2 parts by 3.99e-05 with none of its 2048 input codes different. Positions 32
and 48 agree on all 40 layers; positions 0, 64, 80, 96 and 112 part only where input codes differ.

## The F3 miss: the cause

The suspect was the second int8 quantization, inside each expert: the gated intermediate (`glu_quant` on the card,
`quantizePermuted` on the CPU). A temporary diagnostic captured, per layer and rank in both arms, each expert's gated floats,
their codes and scale, and its contribution (`f3-diag.log`). At position 16, layer 2, one code of one expert differs
(rank 6, expert 14, element 309): the value over its scale is `-34.5000000` on the card and `-34.5000038` on the CPU.
Rounding to even takes the first to -34 and the second to -35. The other 511 codes of that expert are identical, and its
gated floats agree to 2.4e-7.

Over all 8 positions, through the first parting layer, with identical MoE input: that is the only expert whose codes differ;
gated floats agree to 1.1e-6, and the contributions of experts with identical codes to 4.6e-6 (relative L2). The same
positions part at the same layers as in run 2.

## Amendment 2 (after run 2): F3 corrected

**This bar was also changed after data had been seen.** F3 allowed for a rounding boundary in the MoE input only, and the
path has a second int8 vector per expert. Corrected: **at the first layer that parts by more than 1e-5, either the
quantized MoE input differs, or, with identical input codes, at least one expert's gated intermediate differs, every
differing code differs by exactly 1, and at most 2 codes differ per expert.** Anything else fails.

The first wording allowed any difference in an intermediate. It was tightened after review: the intermediates come from the
CPU path under test, so a wrong gate or up computation would have passed. The new wording is stricter, and the captured data
meets it: one code, off by 1.

On the captured data F3 is met at all 8 positions: five part with differing input codes, one (position 16) with the single
intermediate code, and two agree on all 40 layers. `TestMoECPUMissesStep` applies this rule. No computation changed, so run
2's speed and F2' readings were not repeated.

On the final binary, with the corrected test (`final.log`): the Step test passes at all 8 positions, and F1 reads a worst
relative L2 of 1.1e-7 over 24 positions, 50 experts computed on the CPU.

After the rule was tightened, on a build with `main` merged in (`final-review.log`): both pass again; position 16 reads a largest
step of 1 and at most one differing code in an expert.

## Costs

- **Page-locked host memory:** the layer's int8 MoE input (hidden bytes), its scale and routing weights (4 + 4·topK bytes)
  and a mapped CPU sum (4·hidden bytes).
- **Heap:** the permuted input (hidden bytes) and, per rank, 2·moeInter float32, moeInter bytes and hidden float32, plus
  the kernels' own workspace.
- **Device:** a slot identity table (4 bytes a slot). No effect on the longest context.
- **Events:** one CUDA event per (MoE layer, slot).
- **CPU:** the misses run on several cores; the 1-minute load reached 7.0 and 3.9 (of 16 cores) during the pairs of runs 1 and 2.
- **Output:** tokens can differ from the card's own, and **from one run to the next at temperature 0**: the CPU rounds its
  sums differently, and which side computes an expert depends on what the cache already holds.

It engages only with the overlap path and the expert cache, on a plain MoE (not Gemma 4, Inkling 2 or gpt-oss), int4 experts
in goinfer's own packing, SiLU, no expert bias, CUDA graphs off. A load it cannot serve says so and runs without it.

## Rerun

```
CGO_ENABLED=0 go test -c -tags 'cuda goinfer_testhooks' -o cuda.test ./backend/cuda/
cd backend/cuda
GOINFER_HEAVY_TESTS=1 ../../cuda.test -test.v -test.timeout 30m -test.run '^TestMoECPUMisses(AB|Step)$'
```

The model and tokenizer paths are those of `mxLoad` (`moe_streaming_decode_profile_test.go`). Run it under the timing lock
(`repotool timing-lock run`).
