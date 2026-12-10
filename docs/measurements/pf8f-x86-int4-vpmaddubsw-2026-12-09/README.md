# A VPMADDUBSW int4 prefill tile for x86: the effect on time to first token

<!-- citations-at: c64975a96 -->

**Status: the rule below was written before the timed runs and committed first. Nothing after "Rule" is written yet.**

PF8d priced a raw-nibble `VPMADDUBSW` int4 prefill tile on x86 at no more than about 15% of a prefill on a Ryzen 9
5900XT at 12 threads, counted on paper. aikit's branch `int4-vpmaddubsw` builds it: the AVX2 W4A8 tile keeps activation
and weight as bytes (activation offset to unsigned, weight centred, the offset's per-lane correction subtracted after the
`VPMADDWD`) where the old tile widened every byte to int16. The integer lane is exactly the old tile's, so the
tile is meant to change no bit. aikit holds the kernel's rule (follow-up 17 of its CPU-acceleration record); this record
holds the question that is goinfer's: what moving the aikit pin does to the time to first token, and the same-bits check on
real checkpoints.

## Rule, written before the run

**The decision.** Whether goinfer moves its aikit pin to a commit with the tile, with no change to goinfer's code. It is
the repository's four-condition rule for a bit-identical speed change, on one machine, an AMD Ryzen 9 5900XT at
`GOMAXPROCS=12`:

1. **Same bits.** `hash.sh` of PF8c gives the same FNV-64a hash of the last-row prefill logits from goinfer main built
   against the aikit it pins (`v2.1.1-0.20261209074132-4305f635f55a`) and built against the branch, for Qwen2.5-Coder-0.5B,
   1.5B and Phi-3-mini, two prompts and two depths each, at `GOMAXPROCS` 12 and 32 (24 of 24). aikit's own hash, one over
   1,164 int4 matmul shapes (canonical serial and fanned out, and the row4 path), is the same from the old tree and the new
   one, with AVX2 on and forced off, on this machine and on an Intel Core i5-8257U.
2. **Memory not higher.** The tile's scratch is the old int16 row's size (an int8 row and a correction row) plus an
   activation panel of at most 128 KB a worker. Go bytes allocated in a timed prefill are not higher in any cell, and peak
   resident memory is not higher by more than 12 panels (1.5 MB).
3. **Faster on at least 9 of 10 timed pairs.** aikit's `BenchmarkMatmulBTW4A8TilePrefill` (gate and down shapes of the 1.5B,
   M 32 and 512, one worker and 12), old tree against new, five rounds of old new new old, 10 pairs a shape; every one of
   the eight shapes must win at least 9 of its 10 (`kwindow.sh`, `kpairs.py`).
4. **It replaces code.** The old int16 tile and both int16 unpack kernels are gone from aikit.

The prefill cells are the consumer's number: each is reported with its win count and held to no regression (no cell's
median slower by more than 1%). They are not held to 9 of 10: the matmuls are 57% to 89% of an x86 prefill, so what the
tile can move is bounded by that share.

| outcome | what follows |
|---|---|
| all four hold, and no cell's median is slower by more than 1% | the tile ships and the pin moves; this record says which cells show the gain on 9 of 10 pairs |
| a hash differs | nothing ships |
| a benchmark shape wins fewer than 9 of 10 | no tile ships; aikit records the dead end and the pin stays |
| all four hold, and a cell's median is slower by more than 1% | parked: the maintainer decides |

**Design.**

- **Tier:** day. **Testing tier 1:** small real models, the Q4_K_M files (PF8c's `models.sh`). Tier 0 carries the identity:
  aikit's kernel tests against `dotW4A8FoldAVX2`, and the hash checks above.
- **Machine:** AMD Ryzen 9 5900XT (16 cores, 32 threads, 64 GB), `GOMAXPROCS=12`, frequency settings as found and printed
  in the window's header, under the machine's exclusive timing lock for timed work and the shared lock for builds and hashes.
- **Kernel part:** `kwindow.sh`, processes pinned to cores 0-11, `-benchtime 1s`, matched as above.
- **Prefill cells:** Qwen2.5-Coder-0.5B and 1.5B at 512 and 3,900 tokens, four processes a cell, A K K A, through PF8c's
  `cell.sh` (`window.sh`). A is goinfer main built against aikit `9efbfe3`; K is the same code built against the branch
  (`build.sh`). Reading j of A's i-th process is matched with reading j of K's i-th process: 10 pairs a cell, 40 in all.
  A pair is one ratio; nothing is pooled (`pairs.py`).
- **Cell validity:** `repotool void-rule`: a process starts only with the 1-minute load average not above 8.0, all-CPU
  busy not above 10% over 3 s and the available memory not below its need, and is void when system swap grows while it runs,
  when it exits non-zero or prints too few readings. A void process voids its cell or round, which runs again whole, once,
  after the others; the record lists it.
- **Stopping rule:** fixed N. One window, no early stop, no extension, no second window because of how the first reads.
- **Ambiguous band:** the parked row.
