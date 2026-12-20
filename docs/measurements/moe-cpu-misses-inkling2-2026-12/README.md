# The CPU computes Inkling 2's missed experts (`--moe-cpu-misses`), 2026-12

`--moe-cpu-misses` (`docs/measurements/moe-cpu-misses-2026-12/README.md`) serves int4 SiLU experts. This extends it, still opt-in
and off by default, to Inkling 2's experts kept as the GGUF's low-bit blocks (`--native-experts`, the default). Funded by a
maintainer decision of 2026-12-19, against a recommendation not to: a replay model put the gain at 1.01x at 82 expert slots a
layer (an 8 GB card), 1.08x at 46 and at most 1.16x to 1.20x at 18.

**Result, 2026-12-19: the merge bar is not met at any slot count, and nothing merges.** The CPU path decodes at 1.007x of the card's speed at 80 slots a layer, 0.934x at 46 and 0.840x at
18. The code is kept on branch `is4-cpu-misses-native`; the flag still declines Inkling 2 on `main`, and says so.

## Registration (written 2026-12-19, before the code was built or run)

**Question.** At which slot counts, if any, is Inkling-2-Mini's decode faster with the CPU computing the misses?

**Model and box.** `Inkling-2-Mini-UD-Q2_K_XL.gguf` from local NVMe, served options, RTX 2070 SUPER 8 GB, 16-core Ryzen 9 5900XT, memory at
2,133 MT/s, clock boost on. Photo server paused, exclusive timing lock, a 1-minute load above 8 at the start voids a run.

**What the CPU takes.** A visit with two or more misses; one expert alone took the CPU longer (232 us) than the copy it saves. This is a
default to check, not a finding: step 1 reads 1, 2 and 3 as the minimum.

**Instrument.** `TestMoECPUMissesAB` with `GOINFER_INK0_MODEL`: one process, one loaded model, both arms fed the token ids of one greedy
continuation recorded with the path off, one discarded warm-up an arm, then 10 pairs of 128 tokens, the pairs' order alternating (A B B A).

1. **Tuning, not graded.** At 18 slots: minimum 1, 2 and 3 misses, all cores; then the best of them with the process pinned to one core
   complex (`taskset -c 0-7,16-23`). The minimum with the best median becomes the default. Pinning is read as context: the flag does not pin.
2. **Graded.** A fresh run each at the card's own slot count (82 when last read), 46 and 18, with the minimum step 1 chose, unpinned.

**Merge bar, for an opt-in.** At 46 or at 18 slots: median of (off / on) at least 1.05 with the on arm faster in at least 9 of 10 pairs, and
fidelity met at that slot count. The help text then says where it helps and where it does not. Anything less: the branch is
kept, the result recorded here, and nothing merges without a maintainer decision.

**Fidelity.**
- F1, tiny model, every expert a native block (`TestMoECPUMisses_inkling2MatchesTheCard`): logits within relative L2 1e-4 of the card's
  at every position, greedy tokens equal, and the CPU computes exactly the experts a copy of the cache predicts.
- F2', as the int4 path's final rule: over 256 teacher-forced positions, the on arm's median relative L2 from the card's
  logits is at most 1.25x that of a null arm (the card's path, each input element moved one unit in the last place), and its greedy token equals the card's at no
  fewer positions than the null arm's count minus 8.

**Also reported:** device memory and the server's resident host memory, flag on and off, at the card's own slot count.

**Stopping.** One run per cell; a void run is repeated once. No cell is added after reading these.

**Not claimed:** other hosts, other models, throughput with several requests at once.

### Amendment (2026-12-19 16:53 PST, after the tiny model ran and before any cell on the real one)

**F1's 1e-4 bar was wrong, and is replaced.** The first build failed it: logits up to 1.05e-2 from the card's. The path was not at fault. The card alone, with each input element moved
one unit in the last place, drifts by up to 1.15e-2 on this model, because its int8 rounding steps turn a 1e-7 difference into a whole step. The card could not have passed the bar
against itself. F1 is now, on the tiny model:
- each CPU expert output compared is within relative L2 5e-6 of the card's own kernel on the same input, reading the slot the copy filled (33 compared);
- logits within twice the nudged card's worst drift, and greedy tokens equal;
- the CPU computes exactly the experts a copy of the cache predicts. A visit's misses are counted when it starts: the first version of the test also counted an expert an earlier rank of the same visit had evicted.

It passes (5.3e-7 at worst while debugging; logits 1.05e-2 against 1.11e-2) and fails with each of five planted faults: CPU rows never added, the wrong expert copied, a weight 0.1% off, wrong activation constants, the path off.
The merge bar, F2' and the cells are unchanged. The cells run as `run.sh` in this folder.

## Result (2026-12-19, 20:05 to 20:37 PST)

Exclusive timing lock, photo server paused, 1-minute load under 4 at each cell's start, no void cell. Driver 620.70.06; run at dc47d95a8, binaries built at c376bd530 (only `run.sh` differs).

**Tuning, 18 slots (not graded).** The card alone takes 54.5 ms a token with 126.6 misses.

| minimum misses in a visit | experts on the CPU, a token | ms a token | off / on, median |
|---|---:|---:|---:|
| 1 | 126.4 | 81.4 | 0.671x |
| 2 | 114.9 | 71.7 | 0.759x |
| **3** (chosen) | 92.4 | 64.9 | 0.840x |
| 3, pinned to one core complex | 92.4 | 65.3 | 0.837x |

**Graded, minimum 3, unpinned.**

| slots a layer | misses a token | on the CPU | ms a token, card / CPU path | off / on, median | CPU path faster | bar |
|---|---:|---:|---:|---:|---:|---|
| 80 (the card's own) | 9.5 | 0.7 | 22.19 / 22.04 | 1.007x | 10 of 10 | not met |
| 46 | 37.9 | 12.7 | 29.77 / 31.91 | 0.934x | 0 of 10 | not met |
| 18 | 126.6 | 92.4 | 54.61 / 64.97 | 0.840x | 0 of 10 | not met |

The bar needed 1.05x at 46 or 18 slots. At 80 slots the gain is steady but is 0.15 ms a token, from 0.7 experts.

**Fidelity F2' is met in all three graded cells:** median relative L2 0.0217 to 0.0228 against the null arm's 0.0229, and 250 to 252 of 256 greedy tokens equal to the card's against 251.

**Memory, served, at 80 slots, flag off and on:** device 6,866 MiB both; resident host memory 8,500 and 8,512 MB, no swap. (Served with the branch's built-in minimum of 2.)

**Against the prediction.** The replay model put 18 slots at 1.16x to 1.20x if the CPU's work fully overlapped the copies and 0.99x to 1.02x if none did. The build reads below even the second: each
expert sent to the CPU adds 0.11 to 0.21 ms to a token at 18 slots. The model's record names what it leaves out: the readback, the merge, and the CPU's contention with the thread that
launches the kernels. This run does not say how the loss divides among them. The trend is plain without that: the fewer experts the CPU takes, the less it loses.
