# AVX2 kernels for the fused attention tile: the effect on x86 prefill

<!-- citations-at: 2be2205f9 -->

**Status: registered on 2026-12-09, not yet run. The rule below was committed and pushed before the window started.**

A follow-up to [PF8c](../pf8c-prefill-attn-units-2026-12-09/README.md), which left amd64 with no assembly for the fused
tile's matmul epilogue and softmax passes. aikit's branch `pf-fused-avx2` (`34de1b9`, from aikit `653f3bc`) adds them:
`dotFMA3x4Fold`, `fusedScaleMaxAVX2` and `fusedSubAVX2`. Whether those kernels ship is aikit's decision, by the rule in
follow-up 16 of its CPU-acceleration record (under the internal docs of the aikit repository), written there before this
run. This record holds that rule's timed window, and the question that is goinfer's: what moving the aikit pin does to
the time to first token.

## Rule, written before the run

**The decision.** Whether goinfer moves its aikit pin to a commit with the three kernels, with no change to goinfer's
code. The kernels are meant to change no output, so it is the repository's four-condition rule for a bit-identical
speed change, on one machine, an AMD Ryzen 9 5900XT at `GOMAXPROCS=12`:

1. **Same bits.** `hash.sh` of PF8c gives the same FNV-64a hash of the last-row prefill logits from goinfer main built
   against the aikit it pins (`v2.1.1-0.20261209074132-4305f635f55a`) and built against the kernel branch, for every
   model, prompt and depth it runs, at `GOMAXPROCS` 12 and 32. aikit's own hash, one over 2,287 `MatmulBT` shapes and
   one over 384 fused-tile cases, is the same from its old tree and its new one, with AVX2 on and forced off.
2. **Memory not higher.** The kernels take no scratch and allocate nothing. Go bytes allocated in a timed prefill are
   not higher in any cell, and the benchmark's allocations per tile are the same.
3. **Faster on at least 9 of 10 timed pairs.** `BenchmarkAttendTileFused_prefill`, the `f64exp` arm, serial, old tree
   against new: at least 9 of the 10 pairs of each of its seven shapes. The tile is the unit that changes, so it carries
   this condition. The prefill cells are the consumer's number: each is reported with its win count and held to no
   regression (no cell's median slower by more than 1%).
4. **It replaces code.** The strip kernel replaces the per-group call and the Go add for every span it can match, and
   the softmax kernels replace the bodies of the two Go loops.

Attention is 37% and 21% of the two models' x86 prefill at 3,900 tokens and 9% and 5% at 512 (PF8c's per-operation
table), so a 512-token cell can gain a few percent at most, which is why the cells are not held to 9 of 10.

| outcome | what follows |
|---|---|
| all four hold, and no cell's median is slower by more than 1% | the kernels ship and the pin moves; this record says which cells show the gain on 9 of 10 pairs |
| a hash differs | nothing ships |
| a benchmark shape wins fewer than 9 of 10 | no kernel ships; aikit records the dead end and the pin stays |
| all four hold, and a cell's median is slower by more than 1% | parked: the maintainer decides |

**Design.**

- **Tier:** day. **Testing tier 1:** small real models at the prompt lengths where the f32 attention path runs. Tier 0
  carries the identity: aikit's kernel tests against the Go they replace, and the hash checks above.
- **Machine:** an AMD Ryzen 9 5900XT (16 cores, 32 threads, 64 GB), `GOMAXPROCS=12`, frequency settings as found and
  printed in the window's header.
- **Kernel part:** five rounds of four processes, old new new old (`window.sh`, `kcell.sh`), `-benchtime 2s`. The first
  old of a round is matched with its first new and the second new with its second old: 10 pairs a shape, 70 in all
  (`kpairs.py`).
- **Prefill cells:** Qwen2.5-Coder-0.5B and 1.5B at 512 and 3,900 tokens, the Q4_K_M files (PF8c's `models.sh`). Four
  processes a cell, A K K A, through PF8c's `cell.sh`. A is goinfer main built against aikit `653f3bc`, the commit the
  kernel branch starts from; K is the same code built against the branch (`build.sh`). A process loads the model, warms
  up, runs one untimed pass at the cell's depth, then times `Generate(ids[:depth], 1)` to its first token five times.
  Reading j of A's i-th process is matched with reading j of K's i-th process: 10 pairs a cell, 40 in all. A pair is
  one ratio; nothing is pooled (PF8c's `pairs.py`).
- **Cell validity:** the repository's void rule, through `repotool void-rule`. A process starts only with the 1-minute
  load average not above 8.0 (half the cores), all-CPU busy no more than 5% over 3 s and the available memory not below
  its need, and is void when system swap grows at all while it runs, when it exits non-zero or prints too few
  readings. A void process voids its round or cell, which runs again whole, once, after the others; the record lists it.
- **Fit check:** needs of 1,000 and 2,200 MiB (PF8c's readings) against about 60,000 MiB available.
- **Reused readings:** none.
- **Instrument:** `go test -c` binaries, of aikit's `linalg/attn` package and of the decoder package with PF8c's two
  harness files. One toolchain builds every binary.
- **Noise:** the noise registry has no entry for either harness. N is the rule's own 9-of-10 form.
- **Never-swap:** the void rule's swap term.
- **Stopping rule:** fixed N. One window, no early stop, no extension, no second window because of how the first reads.
- **Ambiguous band:** the parked row.
- **Cost:** about 30 minutes under the exclusive timing lock: 20 benchmark processes of about 25 s, 16 prefill
  processes (the longest, the 1.5B at 3,900 tokens, about 2 minutes each), and the waits for the load cap.

## Files

- `window.sh`, `kcell.sh`: the window and its benchmark cells. `kpairs.py`: the benchmark's pairs from a window log.
- `build.sh`: how the binaries were built, and which aikit each links.
- The prefill cells, their pairs and the hash check are PF8c's `cell.sh`, `models.sh`, `pairs.py` and `hash.sh`.
