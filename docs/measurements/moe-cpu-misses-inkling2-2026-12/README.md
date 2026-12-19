# The CPU computes Inkling 2's missed experts (`--moe-cpu-misses`), 2026-12

`--moe-cpu-misses` (`docs/measurements/moe-cpu-misses-2026-12/README.md`) serves int4 SiLU experts. This extends it, still opt-in
and off by default, to Inkling 2's experts kept as the GGUF's low-bit blocks (`--native-experts`, the default). Funded by a
maintainer decision of 2026-12-19, against a recommendation not to: a replay model put the gain at 1.01x at 82 expert slots a
layer (an 8 GB card), 1.08x at 46 and at most 1.16x to 1.20x at 18.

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
