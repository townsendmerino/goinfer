# IS-P52: Qwen3-ASR's conv front end and projector on CUDA, registered 2026-12-18 before any timed or 73-clip run of it

**Question.** With its layers on the GPU, Qwen3-ASR's encoder step still ran its three Conv2d, the positions and the projector on the CPU. This change runs them
on the device too, in float32 as before. Is it faster as served on an RTX 2070 SUPER (8 GB), with the text as good? It decides whether the change merges. No
number here goes to `docs/benchmarks.md`; the comparison with llama.cpp is measured separately.

**Seen before this page.** The tiny encoder's worst row cosine against the CPU is 1.000000 on five clip shapes and under 0.9999 for each of six planted defects. The
real checkpoint's is 0.999999999 on five clips (`TestQwenASR_cudaLayersMatchTheCPU`, bar 0.9999). That test printed exploratory times on a loaded
box that point to a large gain, so the speed's direction is expected.

**The run.** `served_ab.py`, under the exclusive timing lock: `main` against this change, one server at a time.

| gate | passes when |
|---|---|
| G1 speed | the new build is faster on at least 9 of 10 pairs, A B B A, 15 clips a pass after a warm-up, `--ctx 4096` |
| G2 text | at most 51 word errors of 1,150 over the 73 clips, what the build before it read |
| G3 memory and defaults | at the default flags the server loads and keeps 4 KV slots. Peak device and host memory are reported, not graded |

**The batch size** (how many one-second chunks the front end takes at once, `qwenASRFrontChunks`) is chosen before this run from an in-process comparison of 1, 2, 4 and
8 on the 73 clips: the smallest whose time is within 5% of the fastest, because its buffers are held on the card.

**Void.** A pass that starts above a 1-minute load of 8.0, or under 5 GB of available memory, is run again and listed. **Stopping rule:** one run. If G1 or G2
fails, the change does not merge as it is.

**Cost.** About 6 minutes: 20 passes of about 10 to 20 s, and one clip on each build at the default flags.

## Amendment 1, 2026-12-18, after the run was read and before the one below

**G2 read: FAIL.** 58 word errors against the bar of 51, on the pair that sends all 73 clips. G1 and G3 are met. The verdict stands, and nothing below can turn it into a pass.

**The question left.** The two encoders' outputs agree to a worst cosine of 0.999999999 on five clips. Is the front end wrong on some other clip, or does the int4 decoder, whose int8
activation rounding is a step function, change its text for any difference this small? `diagnose_test.go.txt`, in process at the server's defaults, over all 73 clips:

- **Encoders:** the CPU's, the one before (layers on CUDA) and the one after (all on CUDA), each clip's embeddings compared by cosine and by the size of the difference.
- **Check of the instrument:** the texts of the before and after arms must be the served ones.
- **Noise:** the before arm's embeddings plus Gaussian noise as large as the after arm's difference from it, clip by clip, ten seeds. Each seed's word errors.

**Reading.** A clip under cosine 0.9999 means the front end is wrong there, and it is fixed. Otherwise, if 58 is within the range of the ten noise runs, the rise is what any change this small does to this
decoder, and the 51 is one draw from the same spread. If 58 is above all ten, the front end's difference is worse than noise of its size, and the change does not merge. Either way, whether to merge over a
failed G2 is the maintainer's decision.

**Cost.** About 5 minutes under the exclusive lock.

## Amendment 2, 2026-12-18, before its run

**Why.** Before this change merged, `main` took #1921, which spreads Qwen3-ASR's CPU encoder over the cores with the same bits. The front end this change replaces is faster than the one measured above, so
the speed is read again against `main` at `9976fc9d7`, with this change merged on top of it.

**The run.** `served_ab.py` unchanged, the same 10 pairs. G1 and G3 are graded as registered, and this reading is the one quoted. G2's verdict stays FAIL: the word errors are printed again and reported,
not regraded. If G1 fails here, the change does not merge.

**Cost.** About 5 minutes under the exclusive lock.
