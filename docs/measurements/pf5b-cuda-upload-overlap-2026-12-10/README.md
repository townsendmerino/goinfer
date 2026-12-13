# PF5b: the CUDA expert-major prefill queues its expert uploads under the expert kernels

<!-- citations-at: 73ee06640760d033864e6b8148606350fd1c2c35 -->

> **Correction, 2026-12-12: the two wrong results of 2026-12-09 are not shown to come from the upload overlap, and what
> this record offered as evidence that they did not come back does not hold.** A night soak and a day control on the
> unpatched v0.27.0 binaries, on the same model and card and in the same 1,024-row regime
> (`docs/measurements/pt2-cuda-upload-overlap-soak-2026-12/README.md`, called PT2 below, with its section names in
> quotes), found:
> - **Wrong results of the same kind recur, and the overlap is not needed for one.** 3 of 966 gate cells (a cold
>   2,048-token prefill each) had different logits, about 1 in 320. All three took the waited upload, and one was in a
>   process where the overlap was never on ("Control result, 2026-12-12"). One served cell of 27 had a wrong cold
>   16,375-token prefill; that cell had the overlap on ("Result, night of 2026-12-11").
> - **The cause is not known.** The defect is not shown to be in the overlap, and switching the overlap off is not shown
>   to remove it. The overlap is not cleared either: 0 differing cells of 308 with the overlap on, against 3 of 658
>   waited cells, is what chance gives about one time in three if the rate is the same in both ("What the four wrong
>   results have in common, and what they rule out").
> - **490 identical cells are weak evidence.** At about 1 in 320, 490 cells are all identical about one time in five
>   (the same section).
> - **The slot verifier of the 2026-12-09 soak compared no slot on this model,** by a read of its code that was not
>   confirmed by re-running that build ("The slot verifier, and what the earlier one checked"). Its comparison of
>   logits stands.
>
> PT2 soaked one model on one card at one pass width, and it is still being added to: a second control was registered
> in it on 2026-12-12 and has no result as of this correction. The claims corrected are marked C1 to C6 where they
> stand below, with their wording left in place. This record's speed figures, its readings as taken and the decision of
> 2026-12-10 to ship are not changed here; what the stated reasons for that decision rested on is marked (C5), and its
> wording is left to the maintainer.

> **Addendum, 2026-12-13: what PT2 found after the correction above.** The correction gives the counts and readings as they
> stood after PT2's first control. Where it, C1 to C6 and the correction to the "same bits" row say otherwise, this addendum
> has the later reading.
> - **The count.** At 3,600 MT/s, PT2's waited-upload loops gave 9 wrong prefills in 3,036 (about 1 in 337), on the
>   unpatched v0.27.0 test binary (4 in 1,011 waited cells) and on debug builds of it ("The memory-speed test at 2,133 MT/s,
>   2026-12-12 19:47 PST, before any cell"). Every one had the overlap off for that prefill. The one wrong served cell of 27,
>   with the overlap on, is unchanged.
> - **What a wrong result is.** Where the slot check ran after waited uploads, a differing cell came with one byte of one
>   expert's weight stack in a cache slot differing from its host source in one bit, and a second readback gave the same
>   byte ("Fourth control result, 2026-12-12": layer 33, expert 108, `8a` read as `9a`; "Fifth control result, 2026-12-12":
>   layer 4, expert 215, `a4` read as `b4`). Both are bit 4, at offset 3,672 of a 4 KiB page. 5,000 re-uploads of the
>   flipped expert straight after the event, and a bare transfer test of 9.48 TiB ("A bare transfer test, 2026-12-12"),
>   found no flip; PT2 says the bare test does not clear the host memory, the transfer or the card.
> - **The memory speed.** The machine's memory ran at 3,600 MT/s under the firmware's memory profile. A hand-set fabric clock
>   at that speed did not remove the fault ("Memory-speed test result, 2026-12-12"). With the profile off, at 2,133 MT/s,
>   2,880 of 2,880 cells and 48 of 48 reference prefills were identical on one boot ("Two repeats at 2,133 MT/s, result,
>   2026-12-13"). PT2 calls that strong evidence that the memory speed is the cause. Not shown: another boot, which of the
>   two settings the profile changed, the speed at which it breaks, and which part (the memory, the CPU's memory controller
>   or the board).
> - **Decided 2026-12-13:** the machine stays at 2,133 MT/s and memory-speed testing stops ("The maintainer's decision,
>   2026-12-13 04:44 PST"). PT2's v0.26.0 control was not run.
> - **What this changes in the correction above.** "The cause is not known": by strong evidence it is the machine's memory
>   speed; the part at fault is not known. "The overlap is not cleared either": no result implicates the overlap; every
>   counted wrong prefill had it off. C3: the 490 identical cells are evidence of nothing either way; on that machine a run
>   of 490 identical cells came out about one time in five whatever the code. C5: the two results of 2026-12-09 were not a
>   one-off, but they point to the machine and not to this change; the decision to ship stands. C6 and the "same bits" row:
>   their passes stand as passes; a flipped bit makes identical runs differ and cannot make different runs agree.
> - **This record's own readings** (the pairs, the decomposition, the served cell and the device suite, 2026-12-09 and
>   2026-12-10) were taken on that machine at 3,600 MT/s. The timings stand as measured and are not comparable with a timing
>   there at 2,133 MT/s until the old side is measured again ("The maintainer's decision, 2026-12-13 04:44 PST").

**Status: graded on 2026-12-10. The conditions of the bit-identical speed rule hold, so the change ships under it, on by
default.** The rule is the repository's standing one (`CLAUDE.md`, "Measurement discipline").

**Answer.** On Qwen3.6-35B-A3B (int4 bundle, expert staging, `-ctx 32768`) on an RTX 2070 SUPER (8 GB), a cold
2,048-token prefill goes from 6.05 s to 4.84 s (medians of ten interleaved pairs, ratio 1.251, ten of ten faster), and a
cold 16,384-token one from 56.1 s to 46.5 s. Served, the first request of the PF0 set (cold 16,375 tokens) goes from
62.3 s to 48.5 s; llama.cpp reads 45.4 s.

**The two wrong results of 2026-12-09 were not reproduced and are not explained.** *(C1)* An earlier build of this change gave
one gate cell with different logits and one served response with a different text, both between 14:40 and 15:05 PST on
2026-12-09. *(C2)* 490 cells since then, on the same build and later ones, were all identical, *(C3)* including a soak with a slot
verifier. *(C4)* A code read found the event protocol sound. On 2026-12-10 the maintainer declared those two results a fluke and
chose to ship the overlap. *(C5)* This record's gate is the same bit-identical rule as before. It reproduced nothing: every cell
had the same logits and every served response the same text. *(C6)*

**Corrections to the paragraph above, 2026-12-12.** The marks C1 to C6 were added to it and no other word of it was
changed. Each correction is from PT2 (`docs/measurements/pt2-cuda-upload-overlap-soak-2026-12/README.md`), in the
section named.

- **C1, "were not reproduced".** True of the cells run by 2026-12-10, and not true since. On the unpatched v0.27.0
  binaries, 3 of 966 gate cells had different logits and one served cell of 27 had a wrong cold prefill ("Result, night
  of 2026-12-11", "Control result, 2026-12-12"). "Are not explained" stands: the cause is not known.
- **C2, "an earlier build of this change gave".** The build that gave the two results carried this change. That this
  change produced them is not shown. A cold prefill differed in a process where the overlap was never on, so the
  overlap is not needed for a wrong result ("Control result, 2026-12-12"), and which change the defect came with is not
  known ("What the four wrong results have in common, and what they rule out"). The overlap is not cleared: whether
  it makes a wrong result more or less likely is open (the same section).
- **C3, "490 cells since then ... were all identical".** The count stands: they are 490 cells with identical logits.
  They do not show that the results would not come back. At the rate PT2 measured, about 1 in 320 gate cells, 490 cells
  are all identical about one time in five ("What the four wrong results have in common, and what they rule out").
- **C4, "including a soak with a slot verifier".** By a read of its code, that soak's verifier skipped every expert
  stack whose source is not a `.giw` mapping, and the 35B's 80 expert stacks are pinned host copies
  (`probe-sources.log`). So its "0 slot mismatches" was not a check of slot contents on this model. The reading was not
  confirmed by re-running that build ("The slot verifier, and what the earlier one checked").
- **C5, "declared those two results a fluke and chose to ship the overlap".** The decision to ship is not changed by
  this correction. Of the reasons this paragraph gives before it for describing the two results as a fluke, three are
  the claims corrected in C1, C3 and C4; the fourth, the code read, PT2 does not contradict. The sentence is left as
  written for the maintainer.
- **C6, "It reproduced nothing".** True as a reading of this record's 22 gate cells and four served responses, and not
  evidence that the gate cannot give a differing cell. The same gate (`TestPrefillDecomp -decomp.pairs=dma`) on the
  v0.27.0 test binary stopped at a differing cell in 2 of 32 processes on the night of 2026-12-11, and in 1 of 18 with
  the overlap never on ("Result, night of 2026-12-11", "Control result, 2026-12-12"). For the served cell, PT2 found
  that the text hash of a one-token response is a weak detector, and three of the four requests return one token; the
  server's expert-cache counts are the stronger one. This record's served cell passes that check too: its counts in
  `served-o1.txt` equal the reference counts of PT2's `night-2026-12-11/jobB-served-expert-counts.txt` in all four
  requests.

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

**Correction, 2026-12-12, to the "same bits" row.** Its readings stand as taken. Its 22 cells and four served responses
are a sample of a prefill that, on the v0.27.0 binaries, gave different logits in about 1 gate cell in 320, once in a
process where the overlap was never on (C6 above). So the row does not show that a cold prefill of the 35B always
returns the same bits.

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
