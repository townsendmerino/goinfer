# PF5b: the CUDA expert-major prefill queues its expert uploads under the expert kernels

<!-- citations-at: 73ee06640760d033864e6b8148606350fd1c2c35 -->

**Status: graded on 2026-12-10. The conditions of the bit-identical speed rule hold, so the change ships under it, on by
default.** The rule is the repository's standing one (`CLAUDE.md`, "Measurement discipline").

**Answer.** On Qwen3.6-35B-A3B (int4 bundle, expert staging, `-ctx 32768`) on an RTX 2070 SUPER (8 GB), a cold
2,048-token prefill goes from 6.05 s to 4.84 s (medians of ten interleaved pairs, ratio 1.251, ten of ten faster), and a
cold 16,384-token one from 56.1 s to 46.5 s. Served, the first request of the PF0 set (cold 16,375 tokens) goes from
62.3 s to 48.5 s; llama.cpp reads 45.4 s.

**The two wrong results of 2026-12-09 were not reproduced and are not explained.** An earlier build of this change gave
one gate cell with different logits and one served response with a different text, both between 14:40 and 15:05 PST on
2026-12-09. 490 cells since then, on the same build and later ones, were all identical, including a soak with a slot
verifier. A code read found the event protocol sound. On 2026-12-10 the maintainer declared those two results a fluke and
chose to ship the overlap. This record's gate is the same bit-identical rule as before. It reproduced nothing: every cell
had the same logits and every served response the same text.

## What changed

The expert-major prefill (`backend/cuda/moe_expert_major.go:cudaResident.prefillMoEExpertMajorRun`) admits each routed expert into
the C′ cache and runs its kernels. On a miss it used to upload the expert and wait for the upload before queuing the
expert's kernels. It now queues the copy on the DMA stream (`prefillDMAExpert`) and makes the compute stream wait for it
on the device, with no host wait, so the copy runs under the kernels already queued. Each slot has two events. One marks
the last queued launch that reads the slot. The copy that overwrites the slot waits for it. The other marks the copy's end,
and the slot's next readers wait for that. Launch order and arithmetic are unchanged, so every output is the same float.

Copies from pageable host memory are staged. The expert bytes of a `.giw`-mapped stack, and of a `--moe-experts-unpinned`
stack, are pageable. The prefill copies them into a pinned buffer of its own first (`prefillDMACopy`, `pfStage`, sized
for `topK` experts and allocated on the first call that needs it), and queues the copy from there. So no copy on the DMA
stream reads pageable memory. On the 35B every expert stack is a pinned host copy (`probe-sources.log`: 80 pinned stacks,
0 `.giw`-mapped, 0 pageable). The staging is never used there, and the buffer is never allocated.

`prefillDMAOff` is a test seam that sends the prefill back to the waited upload. The pairs below use it as the off arm.

## The rule and the readings

| condition | reading |
|---|---|
| same bits | `TestMoEExpertMajorCUDA_queuedCopiesEqualTheWaitedOnes` holds the queued prefill to the waited one on every residual element of the tiny MoE families, over two passes with three cache slots, so almost every miss overwrites a slot a recent launch still reads. `TestMoEExpertMajorCUDA_residualIdenticalReal` holds the 35B's expert-major residual, overlap on, to the per-row path on all 4,300,800 elements of 2,100 rows. With the other expert-major, grouped-kernel and prefill-MoE identities: 33 pass counting subtests, 1 subtest skips by design (`gemma4-moe-kv-tiny`: not CUDA-resident) (`identity.log`). The 35B's logits hash is `19a448a385cf36a5` in all 22 cells of the pairs, and the four served responses hash as the baseline's |
| memory not higher | peak device bytes live in a pass: 369.20 MiB in both arms (`pairs-dma.log`). The per-slot events are 112 events for 56 slots. The pinned staging buffer exists only on a load with pageable expert sources: 6,912 bytes on the `qwen3moe-tiny` fixture loaded unpinned, none on the 35B |
| faster on at least 9 of 10 timed pairs | 10 of 10; ratios 1.249 to 1.254, median 1.251 (`pairs-dma.log`) |
| replaces code | the overlap is the path whenever the overlap resources exist. The waited upload remains for a load without them (CUDA graphs, `GOINFER_MOE_DMA_OVERLAP=0`) and as the test seam's off arm |

Pairs: ten interleaved pairs in one process, `TestPrefillDecomp -decomp.pairs=dma` at cold 2,048, order off on / on off
alternating. The timed number is the unprofiled wall. Each cell started at a 1-minute load average between 2.1 and 2.5,
against a void bar of 8. Driver 620.70.06.

## Staging pageable copies: red, then green

`TestMoEExpertMajorCUDA_queuedCopiesFromUnpinnedStacksAreStaged` loads `qwen3moe-tiny` with `--moe-experts-unpinned`,
three cache slots and the expert-major path. It counts the asynchronous host-to-device copies whose source is pageable
(`gpu.TraceEvent.Pageable`, set in `UploadAsyncAtFrom`), and compares the queued residual with the waited one.

- Before the staging covered unpinned stacks (commit `af7873ddd`): 156 of 156 queued copies read pageable memory; FAIL
  (`staging-red.log`).
- After (`2c42ae4e3`): 0 of 156; the residual is equal on all 5,120 elements; PASS (`staging-green.log`). On the final
  head (`73ee06640`, with the prefill's own buffer and main merged), the same test passes again with the same counts and
  a 6,912-byte buffer, beside the expert-major, grouped-kernel, prefill-MoE and Inkling 2 CUDA identities and the 35B's
  residual: 46 pass counting subtests, 1 subtest skips by design (`identity-final.log`).

## The prefill by part

`TestPrefillDecomp` on this tree against the tile record's `decomp-final.log` (the tree before this change), one run a
cell, seconds, logits as before:

| cell | wall before | wall after |
|---|---|---|
| cold 2,048 | 6.09 | 4.87 |
| cold 16,384 | 56.07 | 46.50 |
| 2,048 appended at 14,336 | 8.07 | 6.88 |

The profiled parts in `decomp.log` sync the streams at every part boundary, so they serialize the copies the overlap
hides. Use them for the other parts, not for the uploads.

## Served: the four requests of the PF0 record

One cell (`served-o1.txt`; wall seconds; the response text hash of each request equals the baseline's: `0aad7da77d2e`,
`3973e022e932`, `3973e022e932`, `911c867b688b`):

| request | before (tile record, 2026-12-09) | this tree | llama.cpp |
|---|---|---|---|
| r1: cold 16,375 tokens | 62.3 | 48.5 | 45.4 |
| r2: 8,177 tokens appended at 16,376 | 40.0 | 33.0 | 23.4 |
| r3: 2,069 tokens appended at 24,554 | 11.6 | 9.8 | 6.0 |
| r4: the 26,623-token prompt again, 64 tokens out | 115.2 | 2.6 | 1.5 |

The before column is the previous day's session, so it is not a same-session ratio. r4 is not comparable: main now
restores that prompt from the prefix checkpoint (`ckpt_restore=26623` in the server log) and prefills nothing.

## The device suite

The whole CUDA device suite on the final head (`73ee06640`), on an RTX 2070 SUPER with driver 620.70.06, with the
generated fixtures placed (`suite-full.txt`): 1,496 pass, 2 fail, 0 device skips, 301 other skips. The same counts were
read on the head before main was merged (`a40f02b93`).

The two failures fail on main without this change, on the LFM2, LFM3 and Spark tiny fixtures. They are
`TestCUDAStep_tableEqualsTheFlagList` and `TestWalk_equalsLegacy`. Run by name on `origin/main` at `4ca468ce5` with the
same fixtures, both fail with the same messages (`main-reds.log`). Neither fixture is a MoE model, so neither reaches the
expert-major prefill.

## Files

| file | what |
|---|---|
| `identity.log` | the identity tests on the gate head (`b01113dfd`), tiny families and the 35B |
| `identity-final.log` | the identities on the final head (`73ee06640`): tiny families, Inkling 2 on CUDA, the 35B |
| `main-reds.log` | the device suite's two failing tests run by name on `origin/main` (`4ca468ce5`): the same failures |
| `pairs-dma.log` | the ten interleaved pairs |
| `decomp.log` | the decomposition: cold 2,048, cold 16,384, 2,048 appended at 14,336 |
| `served-o1.txt` | the four served requests: wall, token usage, a hash of each response, the server's request lines |
| `probe-sources.log` | the 35B's expert stacks by source kind, loaded as serve loads it |
| `staging-red.log`, `staging-green.log` | the pageable-copy test before and after the staging covered unpinned stacks |
| `run.log` | the gate chain's cell starts with load, free memory and VRAM |
| `suite-full.txt` | the device suite's verdict on the final head, with its provenance |

The gate head `b01113dfd` and the final head `73ee06640` differ by two things. First, the prefill's staging buffer moved
from decode's `dmaStage` to its own `pfStage`. Second, main was merged, which removed decode's staging buffer (#1701) and
touches no prefill code. On the 35B no staging buffer is allocated on either head, and the copies the prefill queues are
the same calls with the same arguments. So the pairs, the decomposition and the served cell stand for the final head,
and its 35B residual is re-read above.
