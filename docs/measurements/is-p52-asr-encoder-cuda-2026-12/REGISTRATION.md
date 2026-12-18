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
