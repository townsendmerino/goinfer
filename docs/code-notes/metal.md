# metal: notes moved out of code comments

History, measurements and open work that used to sit in the comments of `metal`, moved here verbatim by the comment diet
(`docs/completed/task-code-comments-2026-10.md`, CC1). The code comment above each declaration keeps what the code does, its contract and
its guardrails, and points here by heading. This file is off the read path: open it when a pointer sends you. Text is unedited,
except that a `file.go:NNN` reference inside it names the declaration instead (the line numbers had already gone stale).

## batchMaxSeqs

Moved from `backend/metal/batch.go` (the comment opening the file, above `batchMaxSeqs`) on 2026-10-09.

```text
MC3 (docs/tasks/parked/task-concurrency-2026-09.md): batched decode — one decode token for up to batchMaxSeqs sequences in
ONE command buffer, each sequence on its own MC1 resident KV slot at its own position, and every logit bit-identical
to production's single-token forward on that sequence (TestMC3Step_bitIdentical). Everything that is per-row work
runs production's own kernels, per sequence: norm + int8 quantisation, RoPE, the KV store into that sequence's slot,
attention over that slot (attention_fa at or above attnFADepthFloor, exactly as a single-token step would plan it),
ctx quantisation, SwiGLU + quantisation, the final norm. The five matmuls run once for all sequences, on the
matrix units, reproducing production's arithmetic:
  - W4A8 projections (mc3_bt: qkv +bias, o +residual, gate|up; mc3_btd: down +residual): an 8-token fragment column,
    weights built in registers through thread_elements(), each 32-k group's integer sum exact in the f32 fragment
    (nibble-8 and the int8 activations are exact in half), accumulated per lane residue in the decode GEMV's lane
    order and reduced by simd_sum's own xor tree 1, 2, 4, 8, 16 (batchSimdSumTreeOK checks that tree at build);
  - the int8 LM head (mc3_lm): slab integers converted and summed in int32 — the same integer in any order.
Measured: docs/measurements/concurrency-mc3-s0-2026-09-26.md (kernels), concurrency-mc3-s1-2026-09-26.md (in sequence:
B = 4 at 1.73–1.84x one stream's aggregate; B = 1 loses, so the decoder calls this at B >= batchMinSeqs only).
```

## W4F16RowsMax

The W4F16 lane's step runs its projections as decode's GEMV over 2, 3 or 4 rows at a time (`gemv_w4f16_qmv_bias_rows`,
`gemv_w4f16_qmv_resid_rows`, `gemv_w4f16_qmv_swiglu_rows`), so the weights are read once for each run of rows, not once for each
row. `kernels.W4F16RowRun` splits a step: 5 rows run as 3 and 2, 6 as 4 and 2, 7 as 4 and 3, 8 as 4 and 4.

- **Why at most 4 rows a read:** on the M1 Pro an 8-row step was slower as one 8-row read than as two 4-row reads.
- **Why the bits hold:** the kernels keep the one-row accumulation order per row (`TestW4F16QMV_rowsAreTheOneRowKernels`), so a step
  stays single-token decode's bits at every batch size (`TestW4F16Step_rowsShareWeightReads`).
- **No scratch of its own:** the rows' half activations go in the pack buffer `aT` and a run's gated outputs in `guB`, both idle on
  this lane.

## batchMinSeqs

Moved from `backend/metal/batch.go` (the comment above `batchMinSeqs`) on 2026-10-09.

```text
batchMinSeqs is the smallest batch the decoder should send here. At B = 1 the step costs 1.6–1.95x a production
token (the fragment's cost does not shrink with the batch); B = 2 measured 0.98–1.10x (S1), about even, and it
spares the per-token KV-slot rebinding two interleaved single-token decodes would pay.
```

## mc3FARowsOn

Moved from `backend/metal/batch.go` (the comment above `mc3FARowsOn`) on 2026-10-09.

```text
mc3FARowsOn runs the batched step's rows at attention_fa depth through one multi-row dispatch pair (E-P05,
mc3_attention_fa*_rows), bit-identical to their per-row pairs. ON since 2026-10-04 (owner: "turn E-P05 on"): faster in
every cell measured, 1.016x at 2 rows (serve's default slot count) to 1.06x at 8 rows on the 1.5B at depth 1100-2048,
1.029x on the 7B (docs/completed/task-metal-audit-2026-10.md, "E-P05").
```

## mc3AdjRowsOn

Moved from `backend/metal/batch.go` (the comment above `mc3AdjRowsOn`) on 2026-10-09.

```text
mc3AdjRowsOn runs the batched step's per-row qkv and gate|up GEMVs (the sizes calibrateRows gives to per-row) as one
dispatch with each weight tile's B threadgroups adjacent (E-P02, mc3_gemv_w4a8_sa_{bias_}rows_adj), bit-identical to
the B per-row dispatches. ON since 2026-10-04 (owner: "turn ... E-P02 on"); its kernel A/B read 1.11-1.15x on the 7B's
gate|up at B = 2-4 and 1.01-1.04x on the 1.5B's.
```

## calibrateRows

Moved from `backend/metal/batch.go` (the comment above `calibrateRows`) on 2026-10-09.

```text
calibrateRows decides, once, at which batch sizes qkv and gate|up are cheaper as B per-row production GEMVs than as
one fragment dispatch (MC3 S4, docs/tasks/parked/task-concurrency-2026-09.md). The fragment's cost is fixed for any B up to
8, and a GEMV's is per row. On the 7B's large shapes the GEMV is bandwidth-bound and the fragment ALU-bound, so two
GEMVs beat one fragment (gate|up 0.87 against 1.17 ms). Both run on the real weights of the first layers, one layer's
weights per dispatch so the cache does not serve them, median of 7 command buffers after 2 warm-ups. The choice
changes speed only: the per-row path is production's own kernel on each row.
```

## stepVerifyCost

Moved from `backend/metal/batch.go` (the comment above `stepVerifyCost`) on 2026-10-09.

```text
stepVerifyCost is the step-kernel verify's measured cost in single-token steps, indexed by rows verified: the
conservative end of TestMC3Verify_rowCost on the M1 Pro (the 7B at depth 2048, the dearest cell of both models; the
1.5B at depth 128 reads 1.59 / 1.71 / 1.76 at 2 / 4 / 8 rows). 1 row is production's own Forward; 3 and 5-7 are
interpolated; 9 rows are an 8-row step plus one Forward. docs/tasks/parked/task-concurrency-2026-09.md, MC4.
```

## stepVerifyCostW4F16

The same curve on the W4F16 lane, where a step reads the weights once for up to 4 rows (`backend/metal/batch.go:stepVerifyCostW4F16`).
Wall time of `PrefillLastNArgmax` over a single token's `Forward` and argmax, medians of 10 rotated repetitions, Apple M1 Pro, 16 GB,
2026-12-23, Qwen2.5-Coder int4. The table takes the dearest cell of each column.

| model, depth | token, ms | 2 rows | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| 1.5B, 128 | 7.94 | 1.13 | 1.26 | 1.54 | 1.99 | 2.28 | 2.42 | 2.63 | 3.66 |
| 1.5B, 512 | 8.17 | 1.16 | 1.30 | 1.59 | 2.05 | 2.34 | 2.50 | 2.69 | 3.73 |
| 1.5B, 960 | 8.49 | 1.24 | 1.41 | 1.72 | 2.22 | 2.54 | 2.72 | 2.97 | 4.00 |
| 1.5B, 2048 | 9.45 | 1.23 | 1.47 | 1.83 | 2.28 | 2.55 | 2.80 | 3.06 | 4.10 |
| 0.5B, 128 | 4.04 | 1.20 | 1.34 | 1.53 | 2.03 | 2.21 | 2.34 | 2.42 | 3.47 |
| 0.5B, 512 | 4.26 | 1.20 | 1.37 | 1.56 | 2.04 | 2.23 | 2.38 | 2.45 | 3.51 |
| 0.5B, 960 | 4.47 | 1.21 | 1.38 | 1.62 | 2.07 | 2.28 | 2.43 | 2.52 | 3.59 |
| 0.5B, 2048 | 5.49 | 1.18 | 1.38 | 1.61 | 2.02 | 2.26 | 2.44 | 2.58 | 3.69 |

Whole generations of up to 160 tokens on seven prompts, the measured table against W4A8's on the W4F16 lane, 6 interleaved pairs each, on
the 1.5B and the 0.5B: 1.26x and 1.22x on a code edit, 1.39x and 1.56x on an edit of 1,871 tokens, 1.15x and 1.03x on new code, 1.14x and
1.00x on a summary of 1,901 tokens, 1.01x on an open question, 0.99x on a copy, and 0.97x and 0.92x on a summary of 635 tokens. The
measured table drafts a little shorter where the older one drafted the full 8 rows, which costs a round or two on a long copy. Every
generation gave plain decode's tokens.

## promptStepMaxAboveFloor

Moved from `backend/metal/batch.go` (the comment above `promptStepMaxAboveFloor`) on 2026-10-09.

```text
promptStepMaxAboveFloor is the longest suffix the above-floor half of the step route takes (promptStepAboveFloor).
T1.10 measured the step at 0.40× / 0.80× / 1.56× the pass at K = 16 / 32 / 64 on the 1.5B and the 7B
(docs/completed/task-metal-audit-2026-10.md, Batch A), so it stops at the last K measured faster.
```

## promptStepOK

Moved from `backend/metal/batch.go` (the comment above `promptStepOK`) on 2026-10-09.

```text
promptStepOK reports whether PrefillLast takes the step route for n tokens at startPos (E-P01, audit-metal-2026-09-30):
the resident runs the step-kernel verify (VerifyCost: the batched step exists, and no logit transform separates its
rows from Forward's), and the prompt ends below the fast-prefill floor, where the batched pass declines and the
decoder would run the sequential loop. The step's rows are that loop's bits, so this route changes no output.

Above the floor the step is faster than the pass up to K = 32 too, but there it would replace the pass's numerics with
decode's: promptStepAboveFloor, off. A short suffix there is also a chunked prefill's tail, and on the step it differed
from the whole pass the chunks must equal (TestMC5_prefillChunkInvariance's C = 81 case: 20480 of 20480 logits).
```

## prefillByStep

Moved from `backend/metal/batch.go` (the comment above `prefillByStep`) on 2026-10-09.

```text
prefillByStep is PrefillLast on the step kernels (E-P01): the prompt's positions run as consecutive rows of the bound
slot's sequence, batchMaxSeqs at a time, exactly as PrefillLastNArgmax runs a verify, and the last row's logits come
back. forwardMulti is bit-identical to production decode for such rows (TestMC3Verify_sameSlotRowsBitIdentical,
TestMC3Step_promptInRowsBitIdentical), so this is the sequential path's numerics at about a quarter of its time
(T1.10: 0.22× on the 1.5B, 0.25× on the 7B). Pieces before the last run no head at all (R-19, multiNoHead), and the
last piece copies out only its last row (multiLastRow); a one-row last piece runs production's own Forward.
Cancellation is checked between pieces.
```

## expertPool

Moved from `backend/metal/expertpool.go` (the comment above `expertSlot` (it described the pool and the slot view together)) on 2026-10-09.

```text
expertPool is a bounded per-layer LRU pool of N expert slots for SYNCHRONOUS Metal MoE paging.
The gemma4-26b full expert set is 11.96 GB (per-expert W4A8 ≈ 3.19 MB × 128 × 30 layers) — it does
not fit resident, so each MoE layer keeps only N experts on the GPU and stages the routed top-k in
from host (mmap-backed) bytes on demand, evicting the least-recently-used slot. One pool per MoE
layer (experts differ per layer). This is the CPU expertPager (decoder/moepaging.go) analogue for
the Metal backend — the paging half of the synchronous path; the per-layer submit+wait boundary
that reads the router idx before staging lives in the encode path.

Staging is a host→shared-buffer copy (UMA). Eviction is BOOKKEEPING ONLY: it frees a slot for
reuse, it does NOT return pages to the OS (Darwin mmap.Advise(_,false) is a documented no-op) — so
resident footprint must be MEASURED, not inferred from N × per-expert. See
[[metal-moe-paging-needs-speculation]] and the Step-6 budget probe (paging_budget_test.go).

M-11 (audit-metal-2026-09-12.md): slots live in ONE contiguous Buffer per field (guW/guS/dW/dS),
not N separately-allocated Buffer objects. A separate object per slot forced the paged phase-2
encoder to pick a specific Buffer identity at ENCODE time — after staging, which is exactly why
the paged forward could not be pre-encoded into one command buffer with the rest of the token
(the blocker M-11 names). A contiguous pool lets phase 2 bind the SAME buffer identity every
call and read a slot NUMBER at kernel-execution time instead — the same trick the non-paged
stacked-all-E path already uses via rIdx (see moe.go's gemv_w4a8_moe: "idx[slot]*rowsPerExpert").
expertSlot is now a lightweight VIEW into that contiguous storage (Buffer.At()-offset), valid for
GPU-side binding and for gpu.Upload (both respect Buffer's bind offset) but NOT for U32s()/U16s()
(those always read from the buffer's base, ignoring the offset — see preadIntoPoolSlot's doc
comment for why the pread path does its own offset arithmetic instead of relying on a view).
```

## copyBytesToU32Buf

Moved from `backend/metal/expertpool.go` (the comment above `copyBytesToU32Buf`) on 2026-10-09.

```text
copyBytesToU32Buf memcpys little-endian nibble bytes into a uint32 slot buffer's shared contents,
via gpu.Upload rather than a hand-rolled unsafe.Slice reinterpret (N-33, audit-metal-2026-09-12.md):
the source is an unaligned mmap span, which gpu.Upload's byte-slice copy handles just as the old
reinterpret did (a *uint32 alias of it would be misaligned UB — measured 73% of expert spans are
not 4-aligned), but gpu.Upload also bounds-checks src against the buffer's actual allocated bytes
instead of Go's `copy` silently truncating an oversized src with nothing to say so. On LE this
yields the exact words bytesToU32 would build, so paged ≡ non-paged byte-identity is preserved.
Panics on error: every call site's dst is sized for exactly this src by construction (newExpertPool
/ the stage() contract), so a failure here is an invariant violation, not a runtime condition to
recover from.
```

## distinctExperts

Moved from `backend/metal/expertpool.go` (the comment above `distinctExperts`) on 2026-10-09.

```text
distinctExperts is every expert id this pool has EVER staged, across its whole lifetime —
unlike coldStarts (caps at N once the pool fills) or where (only currently-resident), this
answers "how many distinct experts did this layer's routing actually touch" — the floor an
expert-major (route-then-group-then-stage-once) prefill could hit, vs. stages, which also
counts every re-fetch of a previously-evicted-then-needed-again expert (M-05 investigation,
audit-metal-2026-09-12.md). Negligible memory (≤ nE entries); left in production code as
always-on telemetry, same as the counters above.
```

## stagePread

Moved from `backend/metal/expertpool.go` (the comment above `stagePread`) on 2026-10-09.

```text
stagePread, when set (GOINFER_MOE_PREAD=1 on a .giw-mmap'd model), REPLACES the mmap byte-copy:
it preads expert e's nibbles straight into slot s's unified-memory buffers — one syscall, one
large sequential read, zero page faults (cold pread measured 3687 MB/s vs the mmap demand-fault's
375 MB/s, 9.8×). Fetch and copy collapse into the single read. nil ⇒ the mmap byte-copy path.
```

## ensureResidentBatch

Moved from `backend/metal/expertpool.go` (the comment above `ensureResidentBatch`) on 2026-10-09.

```text
ensureResidentBatch is ensureResident generalized over a whole layer's routed top-k at once
(M-12, audit-metal-2026-09-12.md): slot selection and eviction bookkeeping run SEQUENTIALLY
first — the LRU/where/slotExpert state is not safe for concurrent mutation, and two misses in
the same batch must never be handed the same slot — but the actual staging I/O for every miss
then runs CONCURRENTLY. Serial staging at queue depth 1 was the measured bottleneck (per-miss
cost RISING with N, the signature of latency-bound cold reads with one outstanding request);
pread on a shared fd into disjoint destination buffers is safe (each syscall is positional —
it never moves a shared file offset), and the mmap byte-copy path's per-expert source/dest
spans are equally disjoint, so there is nothing here that needs the calls serialized.

A duplicate id within one call (the router selecting the same expert into two of its top-k
slots — not expected, but not assumed impossible either) resolves to the SAME already-picked
slot rather than staging it twice or racing two goroutines over one slot's buffers.

Callers must still serialize ACROSS calls exactly as before (ensureResident's own doc comment:
"the paged forward must submit+wait at each layer before calling this") — this only parallelizes
the I/O WITHIN one call, on the single host goroutine that already owns this pool exclusively.
```

## mc3RowsKernels

Moved from `backend/metal/batch_rows.go` (the comment opening the file, above `mc3RowsKernels`) on 2026-10-09.

```text
MC3 S3 (docs/tasks/parked/task-concurrency-2026-09.md): multi-row forms of the per-row kernels a batched step runs once per
sequence — rmsnorm_quant, quant_vec, swiglu_quant, rope2. Measured (TestMC3StepBreakdown, 2026-09-27): those small
dispatches cost ~1 ms per sequence per step (4.2 of a B = 4 step's 22.6 ms at depth 128, 8.1 of B = 8's 30.1), each
running a single threadgroup, one sequence after another. One dispatch over all rows runs them side by side.

Their BODIES are production's, byte for byte: each variant is derived from allKernels' own source at init, by
renaming the pointer / per-row parameters in the signature and adding a prologue that points them at the row this
threadgroup (or thread) serves. Nothing in a body is retyped, so a variant cannot drift from its kernel — these
kernels round differently when their code shape changes (see rmsnorm_quant's own notes), which is why they are not
hand-copied — and a production signature edit panics here at init instead of silently diverging. They compile into
the resident's main library (same fast-math setting as the originals).
```

## buildDeltaNetLayer

Moved from `backend/metal/deltanet.go` (the comment above `buildDeltaNetLayer`) on 2026-10-09.

```text
Name the missing tensor — see backend/cuda/backend.go's identical check and comment: an empty slice
here becomes a 0-byte device upload, which fails as "invalid length" with no indication of
which of the four small tensors was the culprit. Two different checkpoints have already
failed exactly that way during the CUDA bring-up.
```

## deltaNetKernels

Moved from `backend/metal/deltanet_kernels.go` (the comment above `deltaNetKernels`) on 2026-10-09.

```text
deltaNetKernels — the Gated-DeltaNet decode mixer (Qwen3.5/3.6-MoE, Qwen3-Next, Qwen3.8),
ported verbatim from backend/cuda/deltanet.cu (read its header comment first; this file mirrors it
kernel-for-kernel and keeps the same five-stage split so the CPU capture hook
(decoder.deltaCapHook) gates each stage the same way on both backends).

WHAT IS NEW HERE VS THE OTHER TWO PORTS. WebGPU reused its Mamba-2 engine for the causal conv
and the state plumbing, so only the delta rule was new there. Metal has no recurrent-state
kernel of any kind before this file (same starting point CUDA was in), so every kernel below is
new code, gated from its own input via the capture hook's mixed slot — not just delta_rule.

THE STATE IS STORED TRANSPOSED RELATIVE TO THE CPU, same as CUDA. decoder/deltanet.go holds S
as [hk, hv] and walks it column-wise with stride hv, in two passes. Here S is [hv, hk], so
thread (headV, vd) owns a contiguous row S[headV][vd][0:hk] and reads it stride-1.

delta_gnorm IS NOT the Mamba gated norm. Mamba normalizes the gated product; DeltaNet
normalizes the recurrence output and gates AFTERWARDS. Substituting one for the other measured
cosine 0.986 with a 12x RMS error on the WebGPU side — a plausible tensor of the right shape
and the wrong values.

THE L2-NORM EPSILON (delta_norm) IS A ZERO-GUARD, NOT A PRECISION KNOB: sqrt(1/(ss+1e-6)),
never rsqrt(ss). silu(0) is exactly 0, so an all-zero head is reachable, and rsqrt(0) is +inf,
poisoning every downstream state entry with NaN where the reference yields a finite scale on a
zero vector. This does not show in the chained-drift gate (1e-6 is below f32 resolution at
normal magnitudes) — TestDeltaNorm_zeroHead exists specifically to catch it.

FMA DISCIPLINE. Metal has no per-operation explicit-rounding intrinsics the way CUDA's
__fmaf_rn/__fmul_rn/__fadd_rn does; the whole kernel library compiles under one library-wide
fast-math setting (backend/metal/model.go's preciseMathCompile). fma() below is used ONLY where the
CUDA reference explicitly fuses (__fmaf_rn); every site the CUDA reference deliberately leaves
unfused (__fmul_rn followed by a separate __fadd_rn) is written here as two separate
expressions, mirroring the CUDA source's literal shape rather than a mathematically-equivalent
rewrite — see docs/completed/task-metal-batched-verify-kernel.md on why literal source form, not just
arithmetic equivalence, is what fast-math contraction keys off.
```

## Device

Moved from `backend/metal/device.go` (the comment above `package metal`) on 2026-10-09.

```text
Metal device layer — now aikit's native-GPU substrate (github.com/townsendmerino/aikit/gpu),
lifted verbatim from what used to be this package's metal.go. goinfer keeps its tuned kernels
here and builds them on these device types — the GPU analogue of the linalg relationship. Only
the device TYPES moved; nothing about the decode path changed, so it must stay bit-identical
(the Metal device-parity suite is the tripwire).
```

## NewBufferFloats

Moved from `backend/metal/device.go` (the comment above `NewBufferFloats`) on 2026-10-09.

```text
Thin re-wraps of aikit gpu v0.29.0's type-suffixed-Buffer-API collapse (NewBufferFloats/
NewBufferInt8/NewBufferU32/NewBufferUint32s/NewBufferU16s deleted in favor of the generic
NewBufferOf[T]). Go has no generic methods, so the aikit replacement is a free function
(gpu.NewBufferOf(d, data)); these keep every one of this package's ~500 existing call sites at
their original method-call shape (now a free function taking d first) instead of touching each
one's argument list.
```

## attnGeom

Moved from `backend/metal/geom.go` (the comment above `attnGeom`) on 2026-10-09.

```text
attnGeom is one distinct per-layer attention geometry, shared by every layer that has it.
It exists because Gemma 4's own-forward residency (9c) interleaves two attention shapes in
one model — local (head_dim 256, kv_heads 8, full rotary) and global (head_dim 512, kv_heads
2, partial rotary, K=V) — so geometry can no longer live model-level on *resident. A launch
site that read r.hd/r.nKV/... would silently run every layer at the model-level (uniform)
shape; those fields were REMOVED so binding the wrong source is a compile error, not a review
catch. On a uniform family every layer resolves to the SAME geometry, so geomFor dedups by
value and the whole model shares one attnGeom — byte-identical to the old model-level path.

nH (query heads) is LOAD-BEARING as a model-level field: it is NOT part of the geom key
because it is constant across a family's layers (Gemma 4 varies head_dim and kv_heads, not the
query-head count — 16 in both the 12B and 26B variants), so it stays on *resident. A future
family with PER-LAYER query-head counts would break this: it would have to move nH onto attnGeom
and add it to the key. This comment is the marker that stops the next person bisecting for it.
nHhd = nH*hd DOES vary with hd, so uNHhd is derived per-geometry here. kEqV joins the key
because a K=V layer's V-store behaviour differs from a v_proj layer's even at identical dims
(9c Step 3: V = v_norm(raw k), its own cache) — two such layers must not share a geom.

This mirrors the WebGPU bridge's value-keyed geometry dedup (gpu/, commit 9ec363f): one
geometry object per distinct {hd, nKV, half, kEqV}, shared across the layers that request it.
```

## chainDrainEvery

Moved from `backend/metal/greedy_chain.go` (the comment above `chainDrainEvery`) on 2026-10-09.

```text
The greedy chain: C-B01 of docs/audit-metal-2026-09-30.md (Phase 3 item 5 of docs/completed/task-metal-audit-2026-10.md).

The pipelined executor (execLoop) pre-encodes token t+1 while t runs, but cannot commit it until t finishes: t+1's
input is the embedding of the token t's logits pick, and the host picks it. So between t's last kernel and t+1's
first the GPU waits for the host: completion, 608 KB of logits, the decoder's argmax, the embedding, the commit
(T1.3 measured that idle gap at 0.58-0.66 ms per token on the 0.5B and 1.5B). For greedy decoding the pick needs no
host: each chained command buffer ends with the fused argmax head ForwardArgmax uses (gemv_w8a8_amax then
argmax_finish, writing a 4-byte id) and starts with embed_gather_i8, which writes that id's embedding into r.x from
the int8 embedding table on the device (chainEmbedTable: the LM-head buffers for a tied head, else the host's
table, bound on first use). So t+1 can be committed before t finishes, and the queue runs it right after.

In flight: chainNext commits the buffer after the newest before it waits for the oldest, so the next token is always
queued when the host waits, and one buffer is outstanding between calls. Token t binds uniform set t%2 and writes its
id to chainTok[t%2]; t+1 reads chainTok[t%2] and writes chainTok[(t+1)%2]. Buffers are hazard-tracked (aikit's
default) and the encoder is serial, so Metal orders a buffer's reads behind the previous buffer's writes; the host
rewrites set k only for token t+2, after it has waited for token t, the set's last user. Every chainDrainEvery
buffers the chain waits with nothing queued and drains its autorelease pool (one gap), as execLoop does.

Bit-identical to the full-logits path by construction: the same trunk dispatches with the same values per token, the
argmax ForwardArgmax uses (first maximum wins, as the decoder's), and the host embedding's arithmetic (Embed.Row's
float32(q)*scale). TestGreedyChain_bitIdentical checks it. A chain stopped after an EOS has already run one forward
past it; the K/V it wrote sits past the generation's end and is overwritten before anything reads it.
```

## pagedFenceOn

Moved from `backend/metal/paged_fence.go` (the comment above `pagedFenceOn`) on 2026-10-09.

```text
pagedFenceOn: a paged MoE layer's phase 1 ends with paged_fence, and the host spins on its word instead of sleeping in
waitUntilCompleted (M-11 / C-B03, docs/audit-metal-2026-09-30.md). aikit's C-B03 probe measured the spin waking about
88.5 us sooner per boundary (p50 101.8 against 190.3 us) on a one-word payload. OFF: on M26 (phase 2 async on both
arms) it read 0.878x a token with a busy spin and 0.848x with a 10 us nap, 0 of 9 reps above 1 each, every boundary
fenced and none stale; each fenced phase 1 took about 1.3-1.6 ms to be seen. The likely cost is the system-scope fence
publishing a whole decode layer's writes, which the probe's one word never priced (docs/completed/task-m26-mac-2026-10.md,
"M-11"). Kept, gated bit-exact and not stale (TestPagedFence_bitExactAndNotStale).
```

## pagedFenceSrc

Moved from `backend/metal/paged_fence.go` (the comment above `pagedFenceSrc`) on 2026-10-09.

```text
pagedFenceSrc follows aikit's C-B03 probe (backend/webgpu/metal_fence_probe_test.go, after MLX's kernels/fence.metal): the system
thread scope is not public MSL, so it is built from the compiler's __METAL_MEMORY_SCOPE_SYSTEM__. The router wrote its
ids with plain stores in an earlier dispatch of the same serial encoder; a system-scope fence does not publish
non-coherent stores (the probe saw such a payload stale on 47 of 50 boundaries), so this kernel copies the ids through
coherent(system) stores into a mirror the host reads, fences, then stores the sequence number the host spins on.
```

## dnetPrefillOn

Moved from `backend/metal/prefill_deltanet.go` (the comment above `dnetPrefillOn`) on 2026-10-09.

```text
dnetPrefillOn admits Gated-DeltaNet models to the batched prefill pass. ON since D-B01's grade (2026-10-04,
docs/completed/task-metal-audit-2026-10.md: fidelity SHIPS on Qwen3.5-0.8B, the pass 8.06x the sequential loop at
K = 512); tests turn it off for the sequential arm.
```

## emodelLayerMajorOn

Moved from `backend/metal/prefill_emodel.go` (the comment above `emodelLayerMajorOn`) on 2026-10-09.

```text
emodelLayerMajorOn routes a Gemma 4 E-model's prompt (E2B, E4B: per-layer embeddings, KV-shared layers) through
prefillEModel instead of declining PrefillLast (S9 of docs/completed/task-multimodal-support-2026-10.md). The f16-MMA pass
declines every dense Gemma 4 (head size varies by layer), so without this a text prompt prefilled one token at a
time on the GPU and an image turn prefilled on the CPU. The pass is bit-identical to the sequential loop by
construction (G-S9a); on by default, as the paged 26B's layer-major pass is, with a night speed grade to turn it off
below 1.00x.
```

## emodelBatchedOn

Moved from `backend/metal/prefill_emodel.go` (the comment above `emodelBatchedOn`) on 2026-10-09.

```text
emodelBatchedOn routes a Gemma 4 E-model's prompt through the f16 batched pass (S9 step 2,
docs/completed/task-multimodal-support-2026-10.md) instead of the layer-major one, at or above the fast-prefill floor. ON
since 2026-10-09: G-S9c and G-S9d passed by day, and the night speed rule read 7.04x on a ~512-token text prompt
(10.99 -> 1.57 s TTFT, five passes 6.84-7.42x). Below the floor, on any decline, or with --exact-prefill, the
layer-major pass (bit-identical to sequential) keeps the route.
```

## g4ExpertBatchOn

Moved from `backend/metal/prefill_g4batch.go` (the comment above `g4ExpertBatchOn`) on 2026-10-09.

```text
D-P01's batched expert GEMM (docs/audit-metal-2026-09-30.md; docs/completed/task-m26-mac-2026-10.md, "D-P01"): a
layer-major paged Gemma 4 prefill runs one slot group's routed experts expert by expert, every (row, expert) pair the
group routes to that expert in one pass over its weights, instead of row by row. Bit-identical to the per-row phase 2
(encodeG4Phase2Paged) by construction:
  - gate|up and down run moe_batch_gemv, which computes sa_rows_acc's per-row sums for up to B activations at once:
    each (activation, weight row) accumulator sees exactly sa_rows_acc's operations in its order, and the weights are
    read once for all of them;
  - SwiGLU and its int8 quantisation run mc3_swiglu_quant_rows, swiglu_quant's body per pair;
  - the down projection stores each pair's raw sum, and moe_batch_combine adds a row's k experts in route order with
    the per-row path's own epilogue, fma(wgt*acc, asc, out) from zero. The floating-point order is the per-row one.

g4ExpertBatchOn picks it in g4LayerMajorRows. ON once its gate passes and its speed read clears the owner's bar.
```

## g4LayerMajorOn

Moved from `backend/metal/prefill_g4paged.go` (the comment above `g4LayerMajorOn`) on 2026-10-09.

```text
g4LayerMajorOn routes a paged Gemma 4 MoE's prompt through prefillG4Paged (docs/completed/task-m26-mac-2026-10.md, 4b)
instead of the sequential loop. ON since 2026-10-04 (owner's bar, ship at >= 1.02x for a bit-identical change; a smoke
on M26 read 1.42x); the night grade at M = 128 and 512 turns it off if it reads below 1.00x.
```

## loraQGateGap

Moved from `backend/metal/lora.go` (the file comment opening the file) on 2026-10-09.

```text
Compute-time LoRA on the resident path (G3, docs/completed/task-gpu-paths-2026-09.md).

A LoRA adapter's delta is additive: y[o] += scale·Σ_r B[o,r]·(A·x)[r], applied AFTER the base
projection's matmul, on the SAME input x the base matmul consumed (decoder/lora.go's
applyLoRA, the CPU reference this mirrors). On Metal that input is always the already-quantized
int8 activation buffer feeding the base GEMV (r.aq/r.aSc for q/k/v, r.cq/r.cSc for o, r.mq/r.mSc
for gate/up, r.dq/r.dSc for down) — reusing it means no extra dequantize-and-requantize pass,
and it is what the base weight itself sees, so the two projections agree on precision.

Scope: Model.LoadAdapter (decoder/lora.go) only builds a runtime for the generic dense forward
(rejects MoE, own-forward archs, and the non-gated MLP layout), so encodeAttention/encodeLayer's
plain q/k/v/o/gate/up/down sites are the complete surface this needs to cover — MoE/DeltaNet/
GPT-2 branches never see a non-nil loraLayers because no adapter can be loaded for them.

NOT covered yet: the qGate branch (Qwen3.5-style fused double-width q_proj+gate) in
encodeAttention — LoadAdapter does not exclude that family by name, only by the three checks
above, so an adapter loaded against a qGate family would silently apply no q/k/v delta on Metal.
No family with qGate=true is known to pass LoadAdapter's checks today; if one arrives, this is
the gap to close first.
```

## loadEmbedRow

Moved from `backend/metal/model.go` (the comment above `loadEmbedRow`) on 2026-10-09.

```text
loadEmbedRow dequantizes token `id`'s embedding into the shared input buffer and applies the
arch's embedding scale — the complete "token id → layer-0 input" step.

AUDIT G-02. This exists so the two id-taking entry points cannot disagree with production. The
scale (Gemma's √hidden, FeatEmbedScale) was applied ONLY by decoder.embedResident, on the
ForwardEmb path; Forward and ForwardArgmax took a raw dequantized row straight into layer 0.
Metal declares FeatEmbedScale: true and admits gemma3/gemma4, so both methods returned wrong
logits for those families for any direct caller — and the snapshot golden, which drives exactly
these two methods, pinned that wrong computation as its stored reference. A regression confined
to the embed→layer-0 seam was therefore invisible to the one absolute gate in the Metal suite.

The scale is a no-op (≤1) for every non-Gemma family, so this is inert on the dense archs.
```

## resident.ForwardEmb

Moved from `backend/metal/model.go` (the comment above `ForwardEmb`) on 2026-10-09.

```text
ForwardEmb is Forward given a precomputed embedding[H] (the decoder.ResidentForward shape)
instead of a token id — it copies the embedding into the shared input buffer and skips the
internal embedding lookup. This is the PRODUCTION path: decoder.embedResident does the lookup
and applies any embed scale before calling in.

Numerically identical to Forward(id,pos) when emb is the SCALED embedding row. The previous
wording — "when emb = Embed.Row(id) (the eligible dense archs have no embed scale)" — was the
premise audit G-02 falsified: it stopped being true once Metal declared FeatEmbedScale and
admitted gemma3/gemma4, and Forward carried on ignoring the scale. Forward now applies it
(loadEmbedRow), so the two are equivalent again on every admitted family.
```

## softcapParallel

Moved from `backend/metal/model.go` (the comment above `softcapParallel`) on 2026-10-09.

```text
softcapParallel applies Gemma's final-logit softcap sc·tanh(x/sc) in place, across cores. Every
element is independent and math.Tanh is deterministic, so splitting the loop is BYTE-IDENTICAL to
the serial form (same per-element sc*float32(math.Tanh(float64(v/sc))); disjoint writes, no
reduction/ordering) — gated by TestMetalSoftcapParallel_bitIdentical.

N-09 (audit-metal-2026-09-12.md): this does NOT skip on greedy decode in production, despite
argmax being softcap-invariant (the softcap is monotonic). finalizeLogits calls this whenever
r.finalSoftcap > 0 and runs on EVERY execLoop token (model.go's own call site,
unconditional on sampling mode) — the production decode path. The only site that genuinely
skips it is ForwardArgmax's on-device fused argmax dispatch (which never reads r.logitsHost at
all), and production greedy does not call that (N-03: ResidentGreedy is absent on Metal, so
greedy runs the same full-logits ForwardEmbPipe as sampling and argmaxes host-side). So a Gemma
family pays this 262k-wide tanh loop on every decode token regardless of temperature. At
Gemma's 256k vocab the serial float64 tanh loop is a real per-token tax this fans out over
GOMAXPROCS. Serial below the goroutine-spawn threshold (mirrors parallelF32ToF16).
```

## resident.execLoop

Moved from `backend/metal/model.go` (the comment above `execLoop`) on 2026-10-09.

```text
execLoop is the pinned executor: pipeline commit(t) → pre-encode(t+1) → wait(t). One shared
autorelease pool, drained every drainEvery tokens (with a one-token non-overlapped hiccup so
no un-committed command buffer is live across the drain — keeps the pool LIFO-safe).

A buffer is encoded for a KEY COUNT, not just a head mode: the attention plan (attnPlan) is baked in at
encode time. Each buffer is encoded for the job it will run — the current job's own key count when
encoded fresh, pos+2 when pre-encoded for the predicted next job (the same request, one position on) —
and a pre-encoded buffer whose plan is not the arriving job's is dropped uncommitted and re-encoded. So a
new request, the attnFADepthFloor crossing, or a toggle can never run another position's plan (found
2026-09-25, R17: docs/measurements/metal-decode-attn-r17-2026-09-25.md; TestExecutorAttnPlan).
```

## resident.stopExec

Moved from `backend/metal/model.go` (the comment above `stopExec`) on 2026-10-09.

```text
stopExec shuts down the executor goroutine (if started) and BLOCKS until it has returned —
which is what makes freeing safe. Closing the channel only signals; the loop may still be
waiting on an in-flight command buffer, and releasing a buffer it references is a
use-after-free. (CUDA hit the mirror-image ordering constraint in d8e81cb.)
```

## resident.slotBuffers

Moved from `backend/metal/model.go` (the comment above `slotBuffers`) on 2026-10-09.

```text
slotBuffers returns the paged MoE slot-pool buffers — GPU-READ-ONLY (phase 2 reads them; the pread
stage CPU-writes their contents). Safe to pin resident.

P-22: previously enumerated only g4moe's pool, leaving every OTHER paged-MoE family (Mixtral/
Qwen/GLM/gpt-oss/qwen3_5_moe/qwen3_next — moe.go's generic path, "same mechanism, same
expertPool" per its own doc comment) unpinned and paying the full per-commit re-validation cost
the residency set exists to remove. Both pools hold the identical buffer category the five-arm
bisect (buildResident, above) found the win in — pread-invalidated slot buffers — so this
extends the SAME category to a second architecture family rather than adding a new one.
```

## resident.Close

Moved from `backend/metal/model.go` (the comment above `Close` (it sat above `kvSlotBuf`)) on 2026-10-09.

```text
Close stops the executor, waits for it, then releases every MTLBuffer this resident allocated.
Returns error to satisfy io.Closer and match cuda/gpu's Close() error (audit B-12); teardown
itself can't fail (best-effort native releases), so it always returns nil.

It used to do only the first of those, with the comment "Metal buffers are freed at process
exit (single-model lifetime)". That assumption was false and had teeth: cmd/serve is
multi-model (--model name=path is repeatable) with /admin/models/{load,unload}, so every
load+unload leaked the whole model — weights + per-layer KV + the MoE stacked experts, i.e.
GIGABYTES of unified (system) memory, until the process exited. purego has no ARC and Metal
has no context-destroy to reclaim in bulk, so each buffer must be released explicitly.
Idempotent: ReleaseAll empties the ledger, so a second Close is a no-op (N-11).

⚠ THIS COMMENT IS WHY SOMEONE WILL ADD THE UNSAFE CALL. Read in isolation it says "unload leaks
gigabytes; Close reclaims them", which makes calling Close from handleAdminUnload look obviously
correct. It is not safe TODAY, and the reason is not in this file: serve's unload has a window
between pick() and enter() in which a request still holds lm.model with no lock held, so
TryLock grants the unload while a handler is mid-tokenize against those weights. Adding the call
turns a bounded leak into a use-after-free — on CUDA, a driver SIGSEGV that kills the server.
The blocker is serve's drain, not this teardown. Full account: internal/app/serveapp/admin.go,
handleAdminUnload. Close itself is correct and stays correct; it just has no safe caller yet.
kvSlotBuf is one resident KV slot's per-layer buffers (MC1).
```

## resident.ForwardArgmax

Moved from `backend/metal/model.go` (the comment above `ForwardArgmax`) on 2026-10-09.

```text
ForwardArgmax runs the identical trunk but replaces the full lm head + 608KB readback with
Fable's fused block-argmax (per-tile (maxLogit,rowIdx) → argmax_finish → 4-byte token). It
returns argmax(Forward's logits) — same values, tie-broken first-max-wins — without ever
materializing the logit vector.

N-10 (audit-metal-2026-09-12.md): NOT actually production's greedy decode path — Metal has no
ResidentGreedy implementation, so generateInto's greedy case runs the same full-logits
ForwardEmbPipe every other sampling mode uses and argmaxes host-side (recorded speed-neutral on
UMA: the zero-copy logits view makes the host argmax ~30 µs, not a real cost). This method is
exercised only by tests/gates today; it is the fastest AVAILABLE greedy path, kept as API for a
future wiring, not a claim about what production calls.
```

## attnFACoreCount

Moved from `backend/metal/model.go` (the comment above `attnFACoreCount`) on 2026-10-09.

```text
attnFACoreCount is the M1 Pro's GPU core count attention_fa's split count targets ("kvHead x S
>= 2x the core count", R2's own registered rule): 14 on the M1 Pro R2 was tuned on, which is this
repo's Mac (system_profiler, 2026-10-01; C-D01 in audit-metal-2026-09-30.md read it as 16). It sets
only the legacy kernel's split: the block kernel, which serves G = 6 and 7, uses attnFABlkSplit
(E-D01); changing it changes that split and so the legacy kernel's bits. It is hardcoded, not device-queried: aikit's Device
has no core-count accessor, and this kernel is default-on on every chip via metalAttnFAEnabled()
(2026-09-21) despite being tuned and measured on the M1 Pro alone; a wider port (other Apple
GPU core counts) would need this read from the device, not assumed.
```

## attnFABlkSplit

Moved from `backend/metal/model.go` (the comment above `attnFABlkSplit`) on 2026-10-09.

```text
attnFABlkSplit is the split count the R17 block kernel (attention_fa_blk) runs at. Its split response is not
monotone and not the legacy kernel's: measured 2026-09-25 on the 1.5B at 3900 keys, S = 8/14/16/24/32/48 gave
2.61/2.82/3.37/2.15/2.90/2.36x in-sequence attention, and S = 16 was also best or near-best at 2048 keys and on the
7B. The confirmation run and the fidelity decision were both at S = 16
(docs/measurements/metal-decode-attn-r17-2026-09-25.md). The nKeys/32 cap never binds above attnFADepthFloor.
```

## attnFADepthFloor

Moved from `backend/metal/model.go` (the comment above `attnFADepthFloor`) on 2026-10-09.

```text
attnFADepthFloor is where attention_fa takes over from the shipped kernel. It is 1024 since B-P03
(docs/completed/task-metal-audit-2026-10.md, night of 2026-10-03): T1.2 measured the block kernel at 1.167x the legacy
kernel at 1024 keys on the 1.5B and 1.056x on the 7B, and the fidelity gate at the new depths passed. P1 on both
models put the block kernel's median and p99 relative L2 against float64 below the exact kernel's at 1024, 1280 and
1535 keys; P2 PASSES on the 1.5B at 1024 (KL ratio 0.9987). Below 1024 the two kernels were level (0.97-1.03x), so
the floor stays there. A same-day revert to 1536 was a test artifact: TestSpecNgram_copyOnStepVerify compared spec,
whose prompt reused the cache and re-decoded its last position, against a cold plain arm that had prefilled it, and the
f16 prefill is not bit-identical to decode; spec matches a plain arm on the same reuse exactly, tokens and K/V. The
history below is the original per-query-head kernel's, which set the old 1536 floor.

The original floor, 1536: where attention_fa (at a properly-sized split count) started beating the
shipped kernel — measured directly (TestAttentionFA_speedProbe, since deleted; tight-interleaved min-of-40,
S sized to attnFACoreCount*2): 0.98x at K=1024 (not yet a win), 1.07x at K=1536, climbing to
1.26x at K=3900. S=1 (no split) is NOT a shallow-depth fallback within this kernel — it measured
UNIFORMLY worse than shipped at every depth tried (0.38-0.53x even at K=1024), so below this
floor canUseAttnFA declines entirely and the shipped kernel runs, rather than this kernel at
S=1 as R2's own Build text first proposed ("S=1 below a measured crossover") — a correction the
speed probe surfaced, recorded here rather than silently overriding the brief's own text.
```

## attention_shallow

Decode's kernel below `attnFADepthFloor` for head dims 64 and 128 (`backend/metal/attn_shallow.go`,
`backend/metal/kernels/decode_attention_shallow.metal`).

- **Shape.** One threadgroup of 1,024 threads per query head: 32 simdgroups, each walking every 32nd key with a running softmax,
  then a merge of the 32 partial results. The per-query-head `attention` kernel runs 128 threads per head and stores its scores in
  threadgroup memory before a second pass over V; this one reads K and V once per key and stores no scores. `attention_fa` shares
  one K/V read across a KV head's query group instead, which pays only at depth, so the two meet at the floor.
- **It is on inside an exact-attention scope.** A two-model, block-drafting, sampled or traced speculative generation holds
  `EnterExactAttention` for its whole run, and that scope exists so that a verified position scores exactly as a decoded one.
  `ForwardBatch` and `forwardVerifyArgmax` never run `attention_fa`, so the scope turns it off for single tokens too;
  `attention_shallow` runs in every pass, so it stays. A path that skipped it would make speculation disagree with plain decode below
  the floor (`TestAttnShallow_pathsAgree`). Greedy n-gram speculation holds no scope: it verifies on the batched step, which plans each row as a single token at
  that depth, `attention_fa` included (`backend/metal/batch.go:metalResident.ArgmaxVerifyIsDecode`), so it equals plain decode at
  every depth (`TestNgramSpec_plainDecodePastTheDepthFloor`).
- **The running maximum starts at `-FLT_MAX`, not `-INFINITY`.** The library compiles with fast math, which may assume no
  infinities, and a simdgroup that holds no key (fewer than 32 keys) keeps its starting value.
- **Fidelity.** Not bit-identical to `attention`: `docs/measurements/metal-attention-shallow-PREREGISTERED.md`.

## gemvExtOn

Moved from `backend/metal/model.go` (the comment above `gemvExtOn`) on 2026-10-09.

```text
gemvExtOn routes the int4 GEMVs R18 never reached through its rows-per-simdgroup kernels (D-B04): DeltaNet's qkv and
z projections, and a shared expert's gate|up and down. Each rows kernel is bit-identical to the one it replaces
(same lane-strided words, per-word sum and simd_sum; TestGemvExt_bitIdentical). ON since its grade passed
(docs/completed/task-metal-audit-2026-10.md, "D-B04", night of 2026-10-03): the 9B decodes 1.064x faster at depth 128 and
1.061x at 1024, 7 of 7 reps above 1, logits equal in every rep, against the pre-registered >= 1.02.
```

## attnFABlkAnyG

Moved from `backend/metal/model.go` (the comment above `attnFABlkAnyG`) on 2026-10-09.

```text
attnFABlkAnyG selects the block kernel for the dense group sizes other than the graded 6 and 7 (G = 2, 3, 4, 5 and
8; B-P02). ON since its grade passed (docs/completed/task-metal-audit-2026-10.md, "B-P02", night of 2026-10-03): on the
two G = 2 models, legacy / block attention measured 2.37x and 2.32x (internlm2-1.8b) and 2.47x and 2.30x
(qwen3-0.6b) at 2048 and 3900 keys, 5 of 5 reps above 1, against the pre-registered >= 1.5. The kernel agrees with
g7 head for head (TestAttnFABlk_anyGMatchesG7).
```

## attnFABlk64On

Moved from `backend/metal/model.go` (the comment above `attnFABlk64On`) on 2026-10-09.

```text
attnFABlk64On admits hd = 64 layers to attention_fa through the block kernel's hd = 64 twin (B-P01). ON since its
pre-registered grade passed (docs/completed/task-metal-audit-2026-10.md, "B-P01", night of 2026-10-03), on the 0.5B:
P1, the twin's median and p99 relative L2 against float64 below the exact kernel's; P2 at 3900 keys, critA, critB and
the ceiling hold with a KL ratio of 1.0098 (<= 1.05); speed, legacy / block attention 3.17x at 2048 keys and 3.63x
at 3900 (>= 1.5). The twin is not bit-identical to the per-query-head kernel, which is why it was graded on fidelity.
```

## canUseAttnFA

Moved from `backend/metal/model.go` (the comment above `canUseAttnFA`) on 2026-10-09.

```text
canUseAttnFA reports whether attention_fa may replace the shipped kernel for layer l in the command
buffer being encoded (at planNKeys keys). R2 (docs/completed/red-october.md): dense-GQA only, hd==128
only (the kernel's own cooperative-load tiling is fixed to 32 lanes x half4) — sinks, windows,
and the f32-KV twin are explicitly out of scope until the dense-GQA kernel clears the band (the
brief's own text), same reasoning as canUseF16Lane's family exclusions above it.
```

## buildResident.qGateLayer

Moved from `backend/metal/model.go` (the comment in `buildResident`, above the gated softmax layer branch) on 2026-10-09.

```text
The same family's GATED softmax layer (qwen3_5/qwen3_5_moe/qwen3_next — NOT every
dnetOK family: Olmo Hybrid's full-attention layer is olmo3's plain scheme instead,
AttnGate=false, and falls through to the ordinary branch below — G5,
docs/completed/task-gpu-paths-2026-09.md. This used to be a bare `dnetOK` check, silently
wrong the moment a non-gated hybrid family reached residency, since
Qwen35Params hardcoded attnGate=true). Its q/k/v/o live off qattn, not
lw.QProj/KProj/VProj/OProj,
and q_proj is DOUBLE WIDTH ([query ‖ gate] per head, interleaved — NOT two
concatenated blocks; treating it as an ordinary q_proj yields the first nH/2
heads' query+gate as "queries", plausible logits from the wrong tensor, measured
cosine 0.90 on the WebGPU side). So the fused QKV path doesn't apply here: K‖V
still fuse into L.qkvW (2-way, not 3-way); Q is a separate double-width projection
(L.dnQw/dnQs), split on the ACTIVATION at encode time (delta_qsplit) because the
weight is quantized and slicing rows out of an int4 bundle with per-group scales
is real surgery.
```

## buildResident.lmHead

Moved from `backend/metal/model.go` (the comment in `buildResident`, above the LM head upload) on 2026-10-09.

```text
The LM head is LOGIT-CRITICAL and must stay int8. decoder/weightmat.go: "at int4 they flip
the argmax and tank the cosine (the tied head dots every logit against them)" — which is
why the decoder PINS the embedding/LM-head at int8 even in int4 mode. Metal was
int4-quantizing it anyway, violating that pin. Worst for Gemma: a TIED head, 262k x 2560,
so every one of 262k logits is dotted against int4-mangled embedding rows.
```

## buildResident.sa8

Moved from `backend/metal/model.go` (the comment in `buildResident`, above `bad8`) on 2026-10-09.

```text
C-10: the SA-GEMV decode kernels (gemv_w4a8_sa / _sa_bias / _sa_resid and the MoE variants)
derive the output row from the runtime threadgroup size and — unlike gemv_w4a8_sa_bk — carry
no `row >= N` guard. So an output width N%8 != 0 makes the tail threadgroup rewrite an
already-written row while the true tail rows stay uninitialised scratch: plausible-looking
wrong logits, no error. The attention widths (qDim = nH·hd, kvDim = nKV·hd) are structurally
%8 (hd is 64/128), so the risk is the model-level FFN widths below. Decline any that isn't a
multiple of 8 → the correct CPU path. Every shipped metal-eligible arch is %8 today, so this
declines nothing now; it guards a future odd-width model from the silent corruption.
(The deeper fix — an N param + `row >= N` guard in the SA-family/MoE kernels — touches every
dispatch binding and is deferred as device-validation-gated; this build-time decline is the
safe half for THOSE kernels.)

Vocab is NOT checked here (2026-08-18): it never routes through an SA-family kernel — the LM
head is pinned int8 (line ~624) and only ever dispatches gemv_w8a8_coal (forwardLogits) or
gemv_w8a8_amax (ForwardArgmax). gemv_w8a8_coal addresses its row directly via
threadgroup_position_in_grid, which Metal guarantees correct regardless of a threadgroup's
uniformity — no hazard, %8 or not. gemv_w8a8_amax uses the SAME hazardous tgs-derived
formula as the SA family, but ForwardArgmax now routes a non-%8 vocab around it (full logits
+ host argmax) rather than declining the whole family — see ForwardArgmax. GPT-2 (50257) is
the first family this reaches.
```

## buildResident.attnFABlk

Moved from `backend/metal/model.go` (the comment in `buildResident`, above the `attnFANKV` block-kernel selection) on 2026-10-09.

```text
R17: for the GQA group sizes it was graded at (G = 6, Qwen2.5-1.5B; G = 7, Qwen2.5-7B), attention_fa's first
pass is the block-of-32 kernel attention_fa_blk at a fixed split count of 16 (same grid shape, partial layout
and combine). Every other group size keeps attention_fa and its core-count rule — the block kernel is
instantiated, measured and fidelity-gated only for these two.
```

## buildResident.residencySet

Moved from `backend/metal/model.go` (the comment in `buildResident`, above `paged :=`) on 2026-10-09.

```text
Residency set (default ON when supported + paged; GOINFER_MOE_RESIDENCY=0 opts out). The paged
path submits per-layer, and the pread stage CPU-writes the slot buffers each token — dirtying
their residency so the driver re-validates them every phase-2 commit (~9 ms/CB of GPU-idle-in-
wait). Pinning the SLOT POOL resident holds it across those writes → ~0.44 ms/CB (measured
−11%: 0.61→0.68 tok/s at N=32 on an idle 16 GB box). SLOTS ONLY: a five-arm bisect showed
pinning anything more (weights/KV/scratch) regresses phase 1 in proportion to pin-set size,
read/write-agnostic — pinning helps only the pread-INVALIDATED buffers. FOOTPRINT: the slot pool
is N × MoE-layers × per-expert-bytes (≈3 GB at N=32), PERMANENTLY requested resident; re-measure
the win if N grows or the box is under other load. Capability-gated (macOS 15+); older OSes keep
the correct, slower per-submit path.

P-22: this used to gate on g4moe alone, so a generic paged-MoE model (moe.go's path — same
per-commit re-validation cost, same pread-invalidated slot buffers) never got a residency set
built at all, regardless of what slotBuffers() enumerated.
```

## buildResident.residencyAttach

Moved from `backend/metal/model.go` (the comment in `buildResident`, above `r.residency = rs`) on 2026-10-09.

```text
M-14 (audit-metal-2026-09-12.md): attaching the set at the QUEUE (r.q.AddResidencySet)
used to ride it on EVERY command buffer, so phase 1 carried the ~3 GB of pinned slots in
its referenced set even though it never touches them — +2.07 ms/CB → +62 ms/tok measured
cost. r.residency is instead attached PER-ENCODER, only on phase 2's command buffers
(encodeG4Phase2Paged's / encodeMoEExpertsPaged's callers, via Encoder.UseResidencySet —
aikit gpu/v0.33.1+), which is the buffer category that actually reads it.
```

## Package.model

Moved from `backend/metal/model.go` (the comment opening the file (the package comment)) on 2026-10-09.

```text
Real-model resident Metal decoder — the final GO/NO-GO piece of the spike. Loads a
dense Qwen2/Llama model's int8 weights out of the goinfer decoder, uploads them to
Metal once, and runs the full layer stack per token in ONE command buffer (the tax
requirement). cgo-free throughout (purego-objc + dlopen Metal).
```

## resolveMetalCtxCap

Moved from `backend/metal/model.go` (the comment above `resolveMetalCtxCap`) on 2026-10-09.

```text
resolveMetalCtxCap turns a request into the effective resident KV capacity, mirroring
backend/cuda/resident.go's resolveCtxCap[Fit] in SHAPE: an unpinned load (req <= 0) gets metalCtxCapDefault (4096);
an explicit request up to metalCtxCapMax (32768) is honored (optionally clamped to the model's window);
and a request ABOVE metalCtxCapMax is REFUSED with the numbers. A context the load-time fit guard auto-pinned
(R13; the caller did not choose it) is a ceiling, not a request: it may lower the default, never raise it.
Read as a request it allocated KV several times the default on a tight machine and, above metalCtxCapMax, was
refused, which moved the whole forward to the CPU (C-C01, docs/audit-metal-2026-09-30.md).
```

Since M2 an unpinned load no longer gets a flat 4096: it gets
`metalFitFor`'s answer, below. The rest of the note stands, with "the default" read as "what an unpinned load takes".

## PrefillBlockRows

How Metal bounds a long prompt's prefill memory (`backend/metal/resident_prefill.go:metalResident.PrefillBlockRows`,
`backend/metal/prefill.go:resident.prefillScratchBytes`, `decoder/residency.go:Model.prefillBlockRows`). The gates and readings
are in `docs/completed/task-integration-harness-2026-10.md`, "I8".

- **Why a block.** The batched pass allocates its scratch for every row it is handed: two residual-width buffers, the
  q|k|v and attention outputs and three feed-forward widths, in halves. That is about 144 KB a row on a 7B, so one
  pass over a 21k-token prompt holds 3 GB of unified memory beside the weights and the KV.
- **Where the cut is made.** In the decoder's `residentPrefillSeed`, the one function both resident generation paths
  call, not inside `PrefillLast`: each pass is then an ordinary continuation at a start position, which the pass
  already supports for prefix reuse and for chunked prefill, and cancellation is checked between passes.
- **Why it is exact.** The pass routes on the whole prompt's length and a continuation equals the whole pass
  (`PrefillTailExact`), so a block changes no bit. The decoder asks for both before it splits.
- **Who is not split.** A model on the exact attention kernel: its pass declines past 4,096 keys, and a split would
  run the first blocks on the pass and the rest token by token, where today the whole prompt takes one route. Also
  layer-major routes and E-models (not shown chunk-invariant), an int8 KV cache and `--exact-prefill` (no pass).
- **The size.** The rows that fit 512 MiB, so the bound holds whatever the model's width; a model with narrow rows
  keeps one pass for prompts it handled in one pass before.
- **The price and the pass share their widths** (`prefillWidths`), and a counter at the allocations
  (`prefillScratchSeen`) lets the tests hold the reported figure to what a pass took.

## metalFitFor

The fit-by-default context of an unpinned Metal load (`backend/metal/backend.go:metalFitFor`, `backend/metal/backend.go:metalFitNow`,
`decoder/metal_fitctx.go:Model.MetalFitCtx`). The design, and why each piece is there:

- **One function for the load and for `fit`.** `MetalFitCtx` lives in `decoder` so `internal/app/fitcmd/fit.go:planFor` can
  ask it without linking Metal. Both hand it the registered `metal` memory probe (`metalMemoryCeiling`: the smaller of
  0.70 of RAM and the live available figure) and Metal's default slot count, so they cannot name different contexts
  for one memory figure.
- **The candidate is 16384, not the 32768 ceiling.** It is the size of a coding agent's session (its first request is
  about 11k tokens), CUDA's figure. Every position is allocated up front in every slot, so asking for the ceiling by
  default would hold twice the KV for a length few sessions reach.
- **Slots before context, down to 4096.** With more than one KV slot asked for, the context shrinks until all fit
  (a binary search over Metal's 8-position grid; KV is linear in the context and nothing else in `Plan` grows with
  it). At 4096 it stops, and `metalKVSlots` grants the slots that fit there.
- **The margin (`decoder.MetalFitMarginBytes`, 384 MiB).** `BuildResident`'s guard and `metalKVSlots` read the live
  budget again after the context is chosen. A context taken at the exact edge would fail the guard on a drift of a
  few megabytes, and S18's `shrinkCtxToFit` would then halve it. The margin keeps the choice clear of that edge.
- **Chosen once a build (`metalCtxPlan`).** The budget is live, and `resolveMetalCtxCap` is read several times in
  one build (the guard, the slot count, the KV sizing). `residentPreBuild` makes the choice once and returns it in the
  plan, which `BuildResident` hands to `buildResident` and every reader in the build, so they all see one number. A
  built resident keeps the plan's ceiling and its paging decision (`resident.ctxPlan`); its need asks the fit choice
  again at each read.
- **A paged-MoE load keeps 4096** (`metalPagesMoE`), for the reason CUDA's `-moe-cache-experts` does
  (docs/code-notes/cuda.md#resolveCtxCapFit): the expert pager is sized from what is left after everything pinned,
  so a byte given to KV is a byte its slots never see. `metalPagesMoE` reads the requests and the plan's own paging
  decision, not the resolved slot count: `autoMoESlots` sizes that count from the KV this function decides, and
  reading it here would recurse.
- **A routed MoE that does not fit pages by default** (`pageMoEByDefault`). When the resident does not fit even after
  `shrinkCtxToFit`, and `--moe-cache-experts` was left at its default, `residentPreBuild` starts a new plan that pages
  the experts and runs the guard again on it. A MoE that fits never reaches it, and `--moe-cache-experts=false` keeps
  the decline. `autoMoESlots` solves the guard's own inequality, so the count it picks is one the guard accepts, and
  it stops at 64 a layer (`memprice.MetalAutoMoESlotsMax`), the cap `fit`'s planner applies too.
- **A guard pin is a limit.** `ResidentContextRequest() > 0` without `ResidentContextPinned()` is the load-time
  guard's auto-pin. It goes in as `MetalFitInput.Lower`, which caps the candidate and takes the floor down with it.
- **What the budget already counts.** By the time `BuildResident` runs, a checkpoint loaded onto the heap has
  already lowered the live available figure by its own weights, and `Plan` then prices the weights and their host
  copy against it. That is the guard's own conservatism and the fit inherits it: on a busy 16 GB Mac a 7B does not
  go resident at all, at any context. A sidecar's mapped weights do not have this cost until they are touched.

## tgReduceNorm

Moved from `backend/metal/model.go` (the comment above the `tgReduceNorm`/`tgReduceAttn` constants) on 2026-10-09.

```text
Threadgroup widths for the kernels that contain a CROSS-THREAD FLOAT SUM reduction (a
`red[tid]+=red[tid+st]` tree): rmsnorm sum-of-squares, softmax denominator, qk-norm.

THESE ARE BIT-IDENTITY-LOAD-BEARING, NOT PERFORMANCE KNOBS. Float add is non-associative, so a
tree reduction's result depends on its WIDTH: T threads sum N/T strided partials, then a T-wide
tree — change T and the last bits of the sum move. On CUDA the warp reduce is a fixed 32, so the
coupling can't exist; on Metal the threadgroup width is exactly what you'd sweep for a 5% win, so
every such kernel's numerics are wired to its launch configuration.

The existing gates will NOT catch a change here: paged≡non-paged compares the SAME kernel at the
SAME width (self-consistent — both move together), and GPU-vs-CPU parity is cosine/tolerance. The
coupling only surfaces when a NEW path computes the same reduction at a DIFFERENT width and is gated
byte-exact — which is exactly how the split/staged attention rewrites diverged (a 256-wide softmax
denom vs the shipped 128-wide tree; and it only appeared past nKeys>256, below a short fixture).
So: pin the width here, keep every dispatch of these kernels bound to it, and make any alternate
same-op kernel inherit it. A byte-exact fixture for such an op MUST use context > the width. Max
reductions and simd_sum (32, hardware-fixed) are exempt — associative+commutative, order-exact.
See docs/ollama-chase.md §2 (ground rules) and §A2-Metal.
```

## prefillFeatures

Moved from `backend/metal/model.go` (the comment above `prefillFeatures`) on 2026-10-09.

```text
prefillFeatures is what the f16 MMA prefill kernels (prefill.go) actually implement: a dense
gated FFN (SiLU or GeGLU), per-head QK-norm, a PER-LAYER rope table and window, Gemma's
sandwich norms and (1+w) RMS offset, the embed-scale/final-logit-softcap pair (both applied
OUTSIDE this file — embedResident scales the input embeddings before PrefillLast ever runs,
and PrefillLast's own final step applies softcap — so declaring them here is a pure capability
statement, no kernel change), and MoE (G8's second half, while the attention half batches
normally: by default the FFN half runs expert-major — one batched router GEMM and top-k over all
rows, host grouping, then each active expert over its rows — and GOINFER_MOE_EXPERT_MAJOR=0 keeps
the original row-by-row loop through the per-token decode MoE chain; PrefillLast's L.moe != nil
branch. A paged MoE declines batched prefill altogether; D-D01, audit-metal-2026-09-30.md).
FeatMoEGatedShared (Qwen2-MoE's sigmoid-gated shared expert) comes along for free: it's the
SAME encodeMoESharedExpert dispatch decode already uses, gated/ungated branch and all.
```

## residLayer.delta

Moved from `backend/metal/model.go` (the comment in `residLayer`, above `delta`) on 2026-10-09.

```text
Gated-DeltaNet mixer layer (Qwen3.5/3.6-MoE, Qwen3-Next, Qwen3.8; see backend/metal/deltanet.go).
delta non-nil marks this layer's sequence mixer as the recurrent delta rule instead of
attention: no KV cache, no q/k/v/o, no geom (a DeltaNet layer has no attention geometry —
r.kc[l]/r.vc[l] are left as their zero Buffer for these layers, saving real memory on 3 of
every 4 layers this family has, and encodeLayer never dispatches pKv/pAttn for them).
```

## resident.decodeLaneW4F16

Moved from `backend/metal/model.go` (the comment in `resident`, above `pRmsF16`) on 2026-10-09.

```text
R1 (docs/completed/red-october.md): the W4F16 decode lane — f16 activations, no int8
quantization, gated by GOINFER_METAL_DECODE_LANE=w4f16 (decodeLaneW4F16). Pipelines are
always built ("one binary carries both arms", per the brief); only DISPATCH is
conditional. First slice only: plain dense QKV/o-proj/gate-up (see canUseF16Lane) — down-
proj (the "coal" family) and every special-case path (MoE, paged, sandwich, postOnly,
parallelBlock, qGate, outBias, DeltaNet, nonGatedMLP) stay on the shipped W4A8 kernels.
```

## resident.pAttnFA

Moved from `backend/metal/model.go` (the comment in `resident`, above `pAttnFA`) on 2026-10-09.

```text
R2 (docs/completed/red-october.md): the split-KV decode-attention lane, gridded by (kvHead,
split) instead of by query head, DEFAULT ON since 2026-09-21 (decodeAttnFA, set from
metalAttnFAEnabled(); GOINFER_METAL_ATTN_FA=0 opts out) — see that function's own doc
comment for the gate/speed/verify-oracle history. Pipelines always built; dispatch is
conditional (canUseAttnFA), same "one binary carries both arms" shape as R1's f16 lane
above. hd==128 (or hd==64 through B-P01's block twin, attnFAHeadDimOK), dense-GQA-only (no window/sinks/f32-KV) — see attention_fa's own doc
comment in kernels.go for why, and §2.2/R2's own speed-probe record for why S must be sized
for real occupancy (S=1 is UNIFORMLY worse than the shipped kernel at every depth measured,
not just below some crossover — a correction to this brief's own original "S=1 below a
measured crossover" text).
```

## resident.attnFASplitOverride

Moved from `backend/metal/model.go` (the comment in `resident`, above `attnFASplitOverride`) on 2026-10-09.

```text
attnFASplitOverride, when > 0, replaces attnFASplitFor's split-count rule (the nKeys/32 and
attnFAMaxSplit caps still apply). ZERO in production — set only by tests (R17 step 0 sweeps S to test
whether attention_fa is latency-bound on too few simdgroups in flight). Read inside attnFASplitFor, the
one function both the dispatch grid and setPos's uAttnFANSplit use — and both for the same key count
(the grid's comes from planNKeys) — so the two cannot disagree.
```

## resident.attnFAFloorOverride

Moved from `backend/metal/model.go` (the comment in `resident`, above `attnFAFloorOverride`) on 2026-10-09.

```text
attnFAFloorOverride, when > 0, replaces attnFADepthFloor as the key count at which attention_fa takes over.
ZERO in production — set only by tests (T1.2 of docs/completed/task-metal-audit-2026-10.md: legacy-against-blk arms
below the floor). Read through attnFAFloor by attnPlanFor, canUseAttnFA and canUseAttnFAAt, so the single-token
step and the batched step plan alike.
```

## resident.uAttnFAG

Moved from `backend/metal/model.go` (the comment in `resident`, continuing the trailing comment of `uAttnFAG`) on 2026-10-09.

```text
per-layer dispatch site: a prior version SetU32'd these once per LAYER, i.e. during encodeTrunkCB's
encoding of the NEXT command buffer while the CURRENT one was still executing on the GPU (the
pipelined executor's own "encode t+1 while t runs" design, execLoop). That is a raw CPU write to
shared memory racing a concurrently-running GPU kernel's read of the SAME buffer — Metal's automatic
hazard tracking covers GPU-encoded command dependencies, not this. Reproduced in isolation
(TestAttentionFA_pipelinedEncodeRace, varying nSplit per iteration to make it observable) with
EXACTLY R2's own real-generation signature: iterations 0-1 correct, iteration 2 wrong, an irregular
pass/fail pattern across later iterations — the signature of a genuine race, not a deterministic
logic bug. Root cause of the divergence r2-attn-fa-2026-09-19.md left unexplained.
```

## resident.pLoraDelta

Moved from `backend/metal/model.go` (the comment in `resident`, above `pLoraDelta`) on 2026-10-09.

```text
Compute-time LoRA (G3, docs/completed/task-gpu-paths-2026-09.md — see lora.go). pLoraDelta is
allocated once in BuildResident unconditionally (cheap; same "always create, gate on the
per-model state" shape every other optional pipeline in this struct already uses). Fused
down+up into one kernel/dispatch (P-11, audit-2026-09-10) — t[R] lives in the kernel's own
threadgroup memory now, no device-side scratch buffer to hold between dispatches.
loraLayers is nil until SetAdapter binds one; the dispatch sites (encodeAttention/encodeLayer)
no-op per projection when it is nil or the targeted projection's delta is nil.
```

## resident.loraCacheSrc

Moved from `backend/metal/model.go` (the comment in `resident`, above `loraCacheSrc`) on 2026-10-09.

```text
loraCacheSrc/loraCached are P-10's single-adapter device cache (audit-2026-09-10): the
source layers a bind's device buffers were built from, and those buffers themselves,
KEPT ALIVE across a SetAdapter(nil) clear rather than released — a rebind of the SAME
adapter (the common "one chat session, many turns" shape internal/app/serveapp/main.go's
N-adapters-one-resident design produces) then skips the re-upload entirely instead of
paying it on every generation. See SetAdapter's own comment for the identity check.
```

## resident.embedScale

Moved from `backend/metal/model.go` (the comment in `resident`, above `embedScale`) on 2026-10-09.

```text
embedScale is Gemma's √hidden token-embedding multiplier (FeatEmbedScale); 0/1 ⇒ none.
Applied by the id-taking entry points (Forward / ForwardArgmax) right after the embedding
lookup — the ONE place they differ from ForwardEmb, whose caller has already scaled
(decoder.embedResident). Before audit G-02 this field did not exist and those two methods
silently ran Gemma unscaled; see Forward.
```

## resident.execReq

Moved from `backend/metal/model.go` (the comment in `resident`, above `execReq`) on 2026-10-09.

```text
pipelined logits executor (encode-ahead): a persistent OS-thread-pinned goroutine that
commits token t, pre-encodes t+1 while the GPU runs t, then waits — hiding the ~0.9ms
host encode bubble. Lazily (re-)started on the first ForwardEmbPipe after execReq is nil —
C-07: SetAdapter tears the executor down (stopExec) rather than a sync.Once, because its
pre-encoded t+1 buffer bakes in r.loraLayers AT ENCODE TIME; a bind/switch/clear between
two ForwardEmbPipe calls left that stale buffer to be committed under the NEW adapter
state. ForwardEmbPipe and SetAdapter are never concurrent (the resBusy winner's own
sequential SetAdapter → Forward* → SetAdapter(nil)), so the plain nil-check below needs no
extra lock.
```

## resident.pfErr

Moved from `backend/metal/model.go` (the comment in `resident`, above `pfErr`) on 2026-10-09.

```text
pfErr latches a compile/pipeline-creation failure from ensurePrefill (N-47,
audit-2026-09-10.md): without this, r.pf stays nil after a failure and every later
PrefillLast call re-attempts the full MSL compile from scratch and re-panics identically —
wasted work on every request for the rest of the process's life, not just the first.
```

## int4DirectWords

Moved from `backend/metal/model.go` (the comment above `int4DirectWords`) on 2026-10-09.

```text
int4DirectWords converts a decoder int4 WeightMat's packed nibbles + f32 group scales straight
into Metal's W4A8 buffers (uint32 words + f16 scales) — NO int8 intermediate. aikit's group=32
packing (nib = q+8, byte k/2 low/high) and Metal's packW4A8Row (element k → word k/8, bit
4·(k%8)) are the SAME bytes on little-endian, so the nibbles copy verbatim; only the group
scales narrow f32→f16. Returns ok=false if the weight is not group-32 int4.

This is the fix for Gemma's dormant residual: BuildResident's default path double-quantizes
(f32→int8→int4), and Gemma's low-magnitude attention contexts amplify that int8-intermediate
drift into a catastrophic context error (backend/metal/gemma_sublayer_test.go: L1 cosine craters to
0.649 vs the direct-int4 reference's ~0.93). Consuming the decoder's int4 directly — exactly
what CUDA/WebGPU do — removes the int8 step. Qwen is insensitive to it (ships clean either way).
```

## bytesToU32

Moved from `backend/metal/model.go` (the comment above `bytesToU32`) on 2026-10-09.

```text
bytesToU32 reinterprets a little-endian byte slice as uint32 words (len must be a multiple of 4).
N-29 (audit-metal-2026-09-12.md): b is already the target little-endian word bytes (nothing to
reconstruct arithmetically) — a per-element shift-and-mask loop was doing a byte copy the slow
way. w is freshly allocated (always 4-aligned, unlike the mmap-backed sources int4DirectBytes
exists to avoid this same reinterpret on), so a single bulk copy into its own []byte view is
exactly as safe as manual shifts and orders of magnitude fewer instructions.
```

## int4DirectBytesOnly

Moved from `backend/metal/model.go` (the comment above `int4DirectBytesOnly`) on 2026-10-09.

```text
int4DirectBytesOnly returns a canonical group-32 int4 WeightMat's packed nibble bytes ALIASED straight from the
mmap: no bytesToU32 reconstruction and no per-stage []uint32 allocation (measured on the 26B: ~215 ms and 1.9 GB of
reconstruction per run, both removed). They are byte-for-byte the words int4DirectWords builds (little-endian), so a
byte-copy into a uint32 slot buffer reproduces them exactly (expertpool.copyBytesToU32Buf). The paged MoE stage
functions (buildMoELayer, buildGemma4MoELayer) pair it with the WeightMat's own Int4ScalesF16: re-deriving f16 scales
from an f32 copy on every page-in was ~2.85 GB/token of transient allocation on the 26B (N-20,
audit-metal-2026-09-12.md), and the build-time cache that replaced it duplicated 1361 MB of scales the mapping
already holds (C-P01, audit-metal-2026-09-30.md).
```

## parallelF32ToF16

Moved from `backend/metal/model.go` (the comment above `parallelF32ToF16`) on 2026-10-09.

```text
parallelF32ToF16 converts src (f32 group scales) to dst (f16 bits) across up to 8 workers. In the
gemma4-26b expert-paging path this f32→f16 conversion runs once per expert PER STAGE (~600 stages/
token × ~186K scales) and was ~228 ms/token of staging, arithmetic-dominated (alloc ~27 ms, copy
~5 ms) — but every element is independent and f32ToF16 is deterministic, so splitting it across
cores is a free (no-memory) staging win that is BYTE-IDENTICAL to the serial loop. Serial for small
inputs (the non-paged one-time build, where goroutine spawn would not pay).
```

## maxThreadgroupStageBytes

Moved from `backend/metal/model.go` (the comment above `maxThreadgroupStageBytes` (the comment also held `int4Buf`'s first lines)) on 2026-10-09.

```text
int4Buf uploads a WeightMat as W4A8 (int4, group=32) + f16 group scales. If the weight is
ALREADY int4 (a Quant:"int4" load), it consumes the nibbles directly (int4-direct, no int8
step); otherwise it re-quantizes the int8 weight through the validated packer. One-time at build.
maxThreadgroupStageBytes returns the largest threadgroup staging allocation (bytes) any resident
dispatch will request. The SA-GEMV / MoE kernels stage the GEMV's contraction row into threadgroup
memory at 2 bytes/element (DispatchTG tgBytes = 2·K); the widest staged K is `hidden` (qkv/gate-up),
the q-width `qWidth` = nH·hd (o-proj), or — for MoE — the expert intermediate `moeInter`/`g4moeInter`
(the expert down-proj stages `inter`). The dense down-proj uses the non-staging pGemv, so the dense
intermediate is deliberately NOT counted. Split out so the M-11 budget arithmetic is unit-testable.
N-32: dnValueDim is DeltaNet's out-projection staging width. deltanet.go dispatches pSAResid
with `dp.valueDim*2` threadgroup bytes, and that term was missing here — so on a DeltaNet model
whose value dim exceeds every other staged width, the M-11 budget under-counts and the check
passes on a configuration that then exceeds the device limit at dispatch.
```

## int4BufA.K32

Moved from `backend/metal/model.go` (the comment in `int4BufA`) on 2026-10-09.

```text
The W4A8 layout and every GEMV kernel hard-assume K is a multiple of the group (32): rows are
packed K/8 words + K/32 scales with no partial-group handling. A K%32 != 0 weight would pack a
truncated last group (trailing nibbles decode as −8) with a per-row stride the kernel disagrees
with — silently wrong, or a panic at K<32. Decline so BuildResident falls back to CPU (M-10).
```

## int4Concat.presize

Moved from `backend/metal/model.go` (the comment in `int4Concat`) on 2026-10-09.

```text
N-29 (audit-metal-2026-09-12.md): pre-size from the known final shape (N*K/8 words, N*K/32
f16 scales per group-32 W4A8 tensor — the same formula int4Buf's own int8-fallback branch
already allocates by) instead of growing two nil slices by append, which reallocates+copies
on every capacity doubling across a fused tensor's weights.
```

## int4Concat.noCanonical

Moved from `backend/metal/model.go` (the comment in `int4Concat`) on 2026-10-09.

```text
int4DirectWords already declined above (its own w.Int4() check failed), and this is
not int8 either. The common real cause is the repacked-only int4 policy
(wantsCanonicalInt4, aikit audit M-22): a tensor built with Options.Backend != "cpu"
stays canonical, but one built WITH Backend:"cpu" (or loaded generically and handed
to Metal's own BuildResident out of band — decoder.Load has no way to see that
coming) may have no canonical bytes left at all. Name that condition specifically —
the previous message ("weight kind %q not int8 or int4") both mis-stated the
check (it read Int4()'s narrower "canonical present" ok, not Kind()) and gave no
actionable next step. A tensor that is neither int8 nor int4 at all (a real
programming error reaching this function) still gets a message, just the older,
more generic one.
```

## nativeInt8

Moved from `backend/metal/model.go` (the comment above `nativeInt8`) on 2026-10-09.

```text
nativeInt8 turns the native int8 path on (w8Eligible). ON since 2026-10-04: F3′, F2 (read as hard flips, owner
decision), P2, S and S-auto passed (docs/completed/task-metal-int8-2026-10.md). Tests turn it off for the int4
re-quant arm; it is not an option or an environment variable.
```

## nativeInt4Mix

Moved from `backend/metal/model.go` (the comment above `nativeInt4Mix`) on 2026-10-09.

```text
nativeInt4Mix turns on int4mix's native path (w8AttnEligible: attention W8A8, FFN int4). ON since 2026-10-04: M1 and
M3 passed, and M2 is read as hard flips (owner decision; it passes, 1 against the re-quant's 3), with M4 the night's
prefill confirmation (docs/completed/task-metal-int8-2026-10.md, "Slice 4: int4mix"). Tests turn it off for the re-quant arm.
```

## nativeInt8MoE

Moved from `backend/metal/model.go` (the comment above `nativeInt8MoE`) on 2026-10-09.

```text
nativeInt8MoE admits a generic resident MoE to the native int8 path (w8Eligible; int8 expert GEMVs gemv_w8a8_moe*).
ON since 2026-10-04: X1-X4 passed (docs/completed/task-metal-int8-2026-10.md, "Slice 4: MoE int8"); tests turn it off.
```

## w8PreciseMath

Moved from `backend/metal/model.go` (the comment above `w8PreciseMath`) on 2026-10-09.

```text
w8PreciseMath compiles the library of a model headed for the native int8 path without fast math (owner decision,
2026-10-04, docs/completed/task-metal-int8-2026-10.md): at int8int8 any difference from the CPU is amplified by the
activation quantization, and fast math was about 40% of gate F3's gap (KL(f32 ‖ Metal int8) 0.027917 fast, 0.025440
precise, against the f16-KV CPU's 0.024045). It is decided before the build from the model alone, so a model that
passes w8Weights but is MoE (Gemma 4's parallel dense‖MoE) is excluded here too.
```

## buildResident

Moved from `backend/metal/model.go` (the comment above `buildResident`) on 2026-10-09.

```text
BuildResident builds a Metal resident decoder from an int8-loaded dense Qwen2/Llama
Model. Handles Qwen2 q/k/v bias; assumes no QK-norm / sliding-window / embed-scale
(the DecodeRunnerEligible dense shape), full RoPE via the model's own inv-freq table.
```

## buildResident.kvSlots

Moved from `backend/metal/model.go` (the comment in `buildResident`, above `kvSlots`) on 2026-10-09.

```text
MC1's slot count is priced BEFORE any buffer below exists. Its budget, metalMemoryCeiling, reads the live
available memory; asked after the weights were allocated (as it once was, at the slot-allocation site), that
reading already excluded the resident's own buffers while the base it is compared with (residentNeedBytes)
still counts them — the weights counted twice. Measured 2026-09-26 on the 1.5B at a 1024 context: 2 slots of 8
granted (28 MB each) with a base of 4,044 MB against 5,531 MB live before the build, where 8 fit.
```

## buildResident.preciseMath

Moved from `backend/metal/model.go` (the comment in `buildResident`, above `compile`) on 2026-10-09.

```text
preciseMathCompile (test/measurement toggle, Task 3): fast-math OFF removes the compiler's
contraction/reassociation/transcendental discretion — the axis that makes within-machine
bit-identity fragile to an OS toolchain update. Measure its decode-tok/s cost before adopting.
Default fast-math (measured 2026-08-04: precise costs ~4% @2048 / ~7% shallow and does NOT
improve CPU parity — §A2-Metal). GOINFER_PRECISE_MATH is a documented opt-in for anyone who wants
bits robust to an OS-toolchain update at that cost; the snapshot golden otherwise DETECTS such
drift, which is the cheaper path we chose.
```

## buildResident.kvF32

Moved from `backend/metal/model.go` (the comment in `buildResident`, above `r.kvF32 = false`) on 2026-10-09.

```text
f32 KV path (kv_store_f32/attention_f32) exists but is DISABLED: the matched-input confirmer
proved f16-vs-f32 KV storage is NOT the Gemma crater. The whole crater is Metal's BOS
(position-0) K/V being computed wrong (cos 0.40 vs goinfer); overwriting just that recovers
the context to 0.999. So precision was a red herring (mine and the CUDA box's) — the real
bug is the position-0/attention-sink K/V compute. Kept off until that's fixed.
```

## buildResident.prefillOK

Moved from `backend/metal/model.go` (the comment in `buildResident`, above `missing := m.MissingResidentFeatures`) on 2026-10-09.

```text
prefillOK, derived rather than hand-listed: the f16 prefill kernels implement exactly the
features below, so ANY model needing more (MoE — never packs the dense FFN buffers at all)
declines prefill and falls back to the sequential Forward loop.

G8's Gemma-set admission (prefillFeatures above) is NOT enough on its own for dense Gemma 4:
PrefillLast reads g0 := r.layers[0].geom ONCE and reuses it for every layer's rope/attention
dims — correct for every uniform-geometry family (including Gemma 3's dual-base RoPE, which
keeps head_dim uniform), but Gemma 4's local/global split genuinely varies head_dim per
layer (256 vs 512). decoder.Model.PerLayerGeomOK(backend) answers "does this arch need
per-layer geometry, and does BACKEND declare support" — Metal's DECODE path does (it has
its own per-layer geom seam, encodeAttention's geomFor), so calling it with "metal" would
wrongly clear Gemma 4 here too. Checking !m.HasPerLayerGeometry() directly answers
"does this arch vary per layer at all", the thing this uniform-g0 fast path can't handle
regardless of what Metal's decode path separately supports.
G8 MoE (docs/completed/task-gpu-paths-2026-09.md): Gemma-4's enable_moe_block variant (parallel
dense‖MoE FFN, residLayer.g4moe, encodeGemma4MoEFFN) is a THIRD FFN shape this row's
L.moe != nil branch in PrefillLast does not cover at all — declaring FeatMoE above would
otherwise admit it if it happens to have uniform per-layer geometry (HasPerLayerGeometry alone
only catches the local/global head_dim variance dense Gemma 4 has; nothing about g4moe's
FFN shape is geometry). Explicit, checked directly rather than assumed caught by the other
guard — the exact class of blind spot this doc's own G6 WebGPU incident already burned once.
C-08 (audit-2026-09-10): a PAGED generic MoE's per-layer expGuW/expGuS/expDW/expDS buffers
are zero-value (moe.go — the real weights live in the slot pool instead), but PrefillLast's
row loop calls the same non-paged encodeMoERoute/encodeMoEExperts pair unconditionally.
Same predicate as the dense Gemma-4 MoE guard above, generalized to the generic twin.
A-C01 (docs/audit-metal-2026-09-30.md): the prefill kernels write K/V with kv_store_f16, half per element at
pos*kvDim, but an int8 KV cache (-kv i8) is allocated at one byte per element with separate scale buffers, and
PrefillLast's attention reads the cache as half too. So with -kv i8 every prompt position landed in the wrong
layout and positions at or past ctxCap/2 were written past the buffer. Such a model takes the sequential path,
whose decode kernels write and read the int8 cache.
D-B01: a Gated-DeltaNet hybrid takes the pass only with dnetPrefillOn (on since its grade, 2026-10-04), and only in the shape
prefill_deltanet.go implements: Qwen3.5's pre-norm layers, no LayerNorm bias. Olmo Hybrid (postOnly) stays
sequential.
```

## prefillKernels

Moved from `backend/metal/prefill.go` (the comment above `prefillKernels`) on 2026-10-09.

```text
Prefill kernels — the f16 simdgroup_matrix (MMA) path for fast prompt ingestion. Unlike the
int4/scalar-MAC decode path (which can't amortize batching), an MMA GEMM reuses each weight
across all M prompt rows → ~2.5× the per-token GEMV, flat with M. Activations flow in f16
(no int8 quant); weights stay int4 and are dequanted to f16 in-kernel (no extra RAM). Kept in
a SEPARATE library from allKernels so the decode path is unchanged and prefill is opt-in.
```

## gemmTile

Moved from `backend/metal/prefill.go` (the comment above `gemmTile`) on 2026-10-09.

```text
gemmTile is the tile selector for a rows × N prefill GEMM. Every choice is bit-identical (gemm_w4f16_tile's comment,
TestGemmTile_bitIdentical).

The default (D-B02, docs/completed/task-metal-audit-2026-10.md "D-B02: the 16-row tile"): a threadgroup costs the same
whatever share of its rows is real, so a smaller token tile is taken when it pads the pass to strictly fewer rows:
32 tokens up to 128 rows, 16 up to 16 rows and, when N <= 8192, up to 48. Past those, more row tiles cost more than
the padding they save (TestGemmTile16_probe: 16-token tiles lose from 96 rows, and a 100-token pass ran 0.847x on
all-16-row tiles); a gate|up GEMM as wide as the 1.5B's or 7B's already fills the cores at 64 (the 7B's 40-token pass
ran 0.984x with it on 16-token tiles). A
16-token tile always takes 32 features; otherwise A-P01's feature rule, 32 when N <= 2048 and rows <= 64, so the
narrow GEMMs fill more cores.

A-P01's rule ("a01"): 32 tokens when the pass has at most 32 rows, 32 features when N <= 2048 and rows <= 64.
```

## prefillState.pGemm

Moved from `backend/metal/prefill.go` (the comment in `prefillState`, above `pGemmStore`) on 2026-10-09.

```text
pGemm (gemm_w4f16, no store epilogue) was created but never dispatched — the prefill LM head
moved to pRmsQ + pGemvW8, and every GEMM here uses pGemmStore. Removed (audit R-22 / N-09 class).
```

## parallelEmbedsF32ToF16

Moved from `backend/metal/prefill.go` (the comment above `parallelEmbedsF32ToF16`) on 2026-10-09.

```text
parallelEmbedsF32ToF16 converts M rows of embs (each H wide) into dst[m*H:(m+1)*H] as f16 bits,
splitting across up to 8 workers by ROW — P-14 (audit-2026-09-10): the serial scalar loop this
replaces was 7.3M f32ToF16 calls at M=2048, H=3584 on the TTFT path, and model.go's own
parallelF32ToF16 (built for exactly this conversion in the gemma4-26b expert-paging path)
already proved the parallel split is byte-identical to serial — every element is independent
and f32ToF16 is a pure function of its one input. Not reused directly: embs is [][]float32 (one
slice per row, not necessarily contiguous), where parallelF32ToF16 wants one flat []float32; a
flatten-then-call would pay its own copy, so this splits by row directly instead, over M×H
rather than a flat index range, but is otherwise the same threshold/worker shape.
```

## prefillExactAttnMaxKeys

Moved from `backend/metal/prefill.go` (the comment above `prefillExactAttnMaxKeys` (the comment also held `PrefillLast`'s opening)) on 2026-10-09.

```text
PrefillLast ingests M prompt embeddings at positions startPos..startPos+M-1 in ONE command
buffer via the f16 MMA path (weights read once, amortized across M — unlike the token-by-token
decode loop), populating the resident KV cache, and returns the LAST token's logits[V] (what a
generator needs to sample the first output token). Correctness-gated vs the sequential path.
prefillExactAttnMaxKeys is the exact attention_prefill kernel's bound: it keeps one score per key in
`threadgroup float sc[4096]`, indexed by the key's absolute position, with no tiling (the decode kernels tile theirs,
attnScoreTileBound). F-C02 (docs/audit-metal-2026-09-30.md): above 4096 keys it wrote past threadgroup memory. The
exact kernel runs whenever the fused one cannot (head dim above 128 or not a multiple of 8, or
GOINFER_METAL_FUSED_ATTENTION off), and a resident context reaches 32768 for an explicit -ctx or a guard-pinned load,
so metalResident.PrefillLast declines such a pass to the sequential path. TestPrefillExactAttnBound ties this to the
kernel source.
```

## gemmaPrefillResidScale

Moved from `backend/metal/prefill.go` (the comment above `gemmaPrefillResidScale`) on 2026-10-09.

```text
gemmaPrefillResidScale is s for the families prefillResidScale applies to: the smallest power of two leaving 4x headroom
under f16's 65,504 over Gemma 3 4B's measured residual peak, 295,936 (its <bos> row after layer 31, the same on prompts
of 31 to 3,094 tokens and an image turn; S17's G-RS2 record).
```

## prefillLastImg.release

Moved from `backend/metal/prefill.go` (the comment in `prefillLastImg`, above `scratch :=`) on 2026-10-09.

```text
C5: every buffer above is per-call scratch/uniform allocated onto the device ledger, which
ReleaseAll frees only at Close — so before this fix each PrefillLast leaked ~24 buffers
(~100–150 MB for a 7B; guF alone is Mpad*2I*2), ratcheting until the mustBuf OOM panic killed
serve (that panic is recovered only on the BuildResident path, not here). e.End() below
commits AND waits, so the GPU is finished with them by the time this returns — release each
at end of call. (r.uH / r.uKvDim / r.uHd are resident-owned and reused — deliberately NOT in
this list; releasing them would corrupt the decode path.)
```

## prefillLastImg.qkNormShared

Moved from `backend/metal/prefill.go` (the comment in `prefillLastImg`, the qk_norm block) on 2026-10-09.

```text
Q heads only: a shared layer projects no K. The kernel maps a threadgroup to (row, head) by nH+nKV, so
nKV must be 0 here too, or rows shift and the "K" head normalizes the next row's Q (found by G-S9d).
```

## prefillLastImg.rope

Moved from `backend/metal/prefill.go` (the comment in `prefillLastImg`, above the rope dispatches) on 2026-10-09.

```text
rope q, k (per-row positions) — bind the PER-LAYER RoPE table and window, exactly as decode
does (encodeTrunkInto), not the model-level r.invf/r.uWindow. For a mixed local/global-window
arch the global layers must see window=0, and each layer its own RoPE base; the model-level
bindings applied the local window (and one RoPE table) to every layer (audit M-09). Admitted
prefill archs have a uniform RoPE table (FeatPerLayerRoPE is not claimed), so L.invf equals
r.invf there — this is behaviour-neutral for them and correct for the mixed-window case.
```

## prefillScratchU16

Moved from `backend/metal/prefill.go` (the comment above `prefillScratchU16`) on 2026-10-09.

```text
prefillScratchU16 allocates one of a pass's f16 scratch buffers, n halves, zero-filled. Metal fills a new buffer with
zeros itself (newBufferWithLength), so the pass no longer builds a zeroed Go slice of the same size and copies it in:
on the Qwen1.5-MoE slice that host work was 14.6 ms before a 512-token pass reached the GPU and 77.7 ms before a
2048-token one (TestDB02_expertMajorProbe). prefillScratchCopy restores the copy, for the test that compares the two.

THIS RELIES ON THE ZERO-FILL, and the zero-fill is a Metal property only: aikit's gpu.NewBufferLen* contract says Metal returns zeroed memory and CUDA returns
uninitialized memory, and that code shared across backends must not rely on zeros. These scratch buffers are sized to Mpad rows and the pass writes M of them, so the pad rows hold
the zeros Metal gave them. Metal-only code may do that; a CUDA port of the same pattern must zero the buffer explicitly (Queue.ZeroAsync) or it reads garbage.
TestPrefillScratch_zeroFilled pins the property on this backend.
```

## prefillScratch

Moved from `backend/metal/prefill.go` (the comment above `prefillScratch`) on 2026-10-09.

```text
prefillScratch is prefillScratchU16 for any element type (R-20, docs/completed/task-recompute-audit.md): the pass's f32
and u32 buffers that the router GEMM, the route kernels or the host fill before they are read (the expert-major MoE
branch's moeLogits, moeIdx, moeWgt, rowIdxBuf, rowWgtBuf), and xF, which the embeddings are converted straight into.
Same zero-fill reliance and the same copy arm, plus prefillR20Copy, which copies these alone so a test can time R-20
apart from the scratch ecafa0ae already moved.
```

## moeLayer.pool

Moved from `backend/metal/moe.go` (the comment in `moeLayer`, above `pool`) on 2026-10-09.

```text
pool is non-nil when mo.paged: a bounded LRU slot pool + on-demand staging (expertpool.go),
generalized from the gemma4-only path (gemma4_moe.go) — same mechanism, no gemma4-specific
assumptions in expertPool itself, so this file supplies the stageFn instead of inventing one.
expGuW/expGuS/expDW/expDS stay zero-value when paged (the stacked all-E buffer is exactly the
11.96 GB/19.2 GB this exists to avoid).
```

## moeResident.paged

Moved from `backend/metal/moe.go` (the comment in `moeResident`, above `paged`) on 2026-10-09.

```text
Synchronous paging (GOINFER_METAL_MOE_SLOTS=N>0): generalizes gemma4_moe.go's paging to this
generic MoE shape (Mixtral/Qwen/GLM/gpt-oss/qwen3_5_moe/qwen3_next) — same env var, same
mechanism, same expertPool. N must be >= k (a token's own top-k must fit); N==0/unset ⇒ all
experts resident (today's behavior, unchanged). slotIdx (M-11, audit-metal-2026-09-12.md) is
host-written each token with the pool ROW holding each routed expert, so the paged expert
GEMVs read the right row of the pool's contiguous buffer while rWgt is still indexed by the
selection slot — the reused gemv_w4a8_moe(_wacc[_bias]) kernels compute byte-identically to
the stacked path. Was idxZeros (always 0) back when each slot was its own single-expert
Buffer object; see gemma4_moe.go's gemma4MoeResident.slotIdx doc comment for the full "why".
```

## moeResident.indexSpaces

Moved from `backend/metal/moe.go` (the comment in `moeResident`, above the two-index-spaces table) on 2026-10-09.

```text
TWO INDEX SPACES, DIVERGING ONLY WHEN PAGING IS ON — the same doctrine as backend/cuda/resident.go's
expIdx / expertBiasIdx pair, and adopted here because Metal had the defect that pair exists
to prevent (C-09).
```

## moeResident.indexSpaces.shipped

Moved from `backend/metal/moe.go` (the comment in `moeResident`, below the two-index-spaces table) on 2026-10-09.

```text
With paging off the two are the same buffer, so a site that binds the wrong one is correct in
every configuration anyone has run and wrong — silently, with plausible logits — in the one
configuration that needs it. That is exactly what shipped: the paged encoder passed idxZeros
to both roles, so gpt-oss's stacked expGuBias/expDBias tables were addressed by a constant
zero and every routed expert got expert 0's bias.
```

## errPagedExpertsNotInt4

Moved from `backend/metal/moe.go` (the comment above `errPagedExpertsNotInt4` (the comment also held `buildMoE`'s opening)) on 2026-10-09.

```text
buildMoE builds the resident-level MoE state (pipelines, config, uniforms, scratch) from a
dense-shaped model that actually declares an MoE FFN. Returns nil when the model is not MoE,
and an error for an MoE variant this path does not implement (so BuildResident declines →
CPU fallback rather than running wrong).
errPagedExpertsNotInt4 is the expert cache's decline for experts it cannot stage (the option-path admission doc's
§4.3 finding 2, G-2). Paging copies each expert's int4 bytes into a slot as they are stored; a non-paged resident
re-quantizes int8 experts to int4 while it stacks them, which a per-token stage cannot afford. Checked before the
build, so it is a named decline rather than the panic buildMoELayer and buildGemma4MoELayer used to raise (a
recovered "metal build panicked").
```

## buildMoE.gemma4

Moved from `backend/metal/moe.go` (the comment in `buildMoE`, above the `HasGemma4MoEResident` check) on 2026-10-09.

```text
Gemma 4's enable_moe_block (gemma4_text, 26B-A4B) sets arch.MoE, so MoEParams reports
ok — but it is NOT the generic Mixtral/Qwen shape this path implements. It is a parallel
dense‖MoE FFN with gelu-tanh experts (gemv_w4a8_moe's epilogue is SiLU), a weightless router
pre-norm + learned [hidden] scale + per_expert_scale, and seven norms. Building it here would
run a wrong (SiLU, plain-router) MoE. Decline until the Metal gemma4MoeMLP path lands (9c
Step 5) so gemma4_text falls back to CPU rather than mis-running — same discipline as CUDA's
isG4MoE split (backend/cuda/backend.go). Dense Gemma 4 has no MoE, so it returns nil,nil above and
admits normally; this only gates the MoE variant.
```

## buildMoE.pread

Moved from `backend/metal/moe.go` (the comment in `buildMoE`, above the `GOINFER_MOE_PREAD` branch) on 2026-10-09.

```text
Stage experts by pread'ing their nibbles straight into the slot buffers instead of byte-copying
off the mmap — the refinement gemma4_moe.go measured (cold A/B: 1892→1488 ms/tok, 1.26×; major
faults 92.8→0.0/stage, the demand-fault page-in gone) applied to this shape. DEFAULT ON; needs a
.giw-mmap'd model, since the offsets are into that file. Re-opened once, shared across layers.
GOINFER_MOE_PREAD=0 opts out (the mmap byte-copy baseline, kept for the A/B). If the open fails
or the model isn't .giw-backed, buildMoELayer falls back to the byte-copy.

GOINFER_MOE_NOCACHE is deliberately NOT wired here: gemma4 measured it and DECLINED (no effect,
and its motivating evidence was an ordering confound — see buildGemma4MoEResident). Porting a
declined flag would re-open a settled question.
```

## buildMoELayer.paged

Moved from `backend/metal/moe.go` (the comment in `buildMoELayer`, above the paged branch's `gw0`) on 2026-10-09.

```text
Paged: don't stack the experts (that is the multi-GB set this exists to avoid). Build a
bounded LRU slot pool + a stage fn reading expert e's W4A8 bytes from the layer's own
WeightMats on demand. Per-expert buffer sizes come from expert 0. Mirrors
buildGemma4MoELayer's paged branch exactly (byte-copy staging; no pread fast path here —
that was a later, separately-measured refinement on top of a working paged baseline).
```

## buildMoELayer.scales

Moved from `backend/metal/moe.go` (the comment in `buildMoELayer`, above the paged `stage` func) on 2026-10-09.

```text
C-P01 (audit-metal-2026-09-30.md): each expert's f16 scales are read from its own WeightMats
(Int4ScalesF16), which a v14 metal or v15 .giw aliases from the mapping. This used to be a
build-time heap cache (N-20, which replaced a per-page-in f32→f16 conversion), holding the
same bits again (1361 MB on the Gemma 4 26B, measured 2026-10-02, T1.8).
```

## encodeMoEFFNWithX

Moved from `backend/metal/moe.go` (the comment above `encodeMoEFFNWithX`) on 2026-10-09.

```text
encodeMoEFFNWithX records the MoE FFN for one layer, replacing the dense gate/up/swiglu/down
dispatches. post-attn norm → router logits → on-GPU top-k → per-selected-expert
gate|up/swiglu/weighted-down → optional shared expert. Value-independent (idx/wgt read at
kernel-execution time), so the encode-ahead executor still pre-encodes it. x is the
post-attention hidden state to route from (r.x for the decode path; a caller-owned buffer for
batched prefill, hence the WithX form rather than a fixed r.x read).

This is the NON-PAGED path: it reads the stacked all-E buffers (ml.expGuW/expGuS/expDW/expDS),
which stay zero-value once the layer is paged (see moeLayer's own comment on the pool field).
forwardLogitsMoEPaged never reaches here for a paged layer (it tears the layer into
encodeMoERouter + encodeMoEExpertsPaged around a host readback instead) — the panic below is a
chokepoint against every OTHER caller of encodeLayer (Forward, ForwardArgmax,
forwardHiddenNoHead's encodeTrunkInto) reaching a paged layer through the non-paged encoder and
silently computing off zero-value weights instead of failing (audit-metal-2026-09-12.md C-02).

FinishEncoding before the panic: e already has this layer's attention/mixer dispatches recorded
(encodeLayer calls this after encodeAttention/encodeDeltaNetMixer), and Metal asserts if a command
encoder is released without endEncoding — an uncommitted, never-`.End()`'d Encoder left for the Go
GC to finalize hits exactly that assertion (observed: "[_MTLCommandEncoder dealloc]: failed
assertion" on the first version of this guard). Ending encoding without committing discards the
partial work cleanly with no GPU execution and no side effect on r.x.
```

## moeKSlotsOn

Moved from `backend/metal/moe.go` (the comment above `moeKSlotsOn` (the comment also held `encodeMoEExperts`'s doc)) on 2026-10-09.

```text
encodeMoEExperts runs the k selected experts out of the STACKED all-E buffer (ml.expGuW/expDW,
indexed by rIdx at kernel-execution time) plus the optional shared expert. The non-paged path.

dst is the down-projection's accumulate target — decode's own caller (encodeMoEFFN) always
passes r.x (the shared F32 residual stream), but G8's batched-prefill MoE row loop
(backend/metal/prefill.go, docs/completed/task-gpu-paths-2026-09.md) needs the SAME expert-loop math to
accumulate into an isolated F32 scratch buffer instead, since prefill's own residual (xF) is
F16 and these kernels are F32-only — added into xF's row by a SEPARATE small kernel afterward,
not by pointing these dispatches at xF directly (a type mismatch: `device float*` vs `half*`).
moeKSlotsOn selects D-P03's k-slot dispatches where the shape admits them. Off: PARKED 2026-10-04, bit-identical
but 1.019x on the Qwen1.5-MoE slice's token (21.5 us per MoE layer at k = 4), the owner's park zone for speed
(docs/completed/task-metal-audit-2026-10.md, "D-P03"). Tests turn it on for the k-slot arm.
```

## metalBackend.memoryProbe

Moved from `backend/metal/backend.go` (the comment in `init`, above the memory-probe registration) on 2026-10-09.

```text
residentFitsMemory's own budget, exposed to decoder.Model.Plan (docs/tasks/task-fit-to-hardware.md
Phase 1) via the SAME arithmetic — not a live "available" query, deliberately: darwin's UBC
reclaim makes "available" report what survived rather than what can be asked for (the
residentMemFraction comment above this file's own guard). Plan sees exactly the number the
real guard would judge it against, so the two can never disagree.
```

## metalBackend.BuildResident.guard

Moved from `backend/metal/backend.go` (the comment above the memory-guard checks in `BuildResident`) on 2026-10-09.

```text
FITS-IN-MEMORY GUARD. Metal's unified memory IS host RAM, and it WIRES the mmap pages a
command buffer touches, so a model whose weights exceed RAM does not merely run slowly —
it pages until swap is exhausted. Measured 2026-08-31 on a 16 GB MacBook with gpt-oss-20b
(11.28 GB of weights): swap went to 35.98 GB of 36 GB, the process sat in uninterruptible
I/O wait with RSS creeping 1.8 -> 2.0 GB over 12 minutes, and the load NEVER completed and
never declined. Declining is strictly better than that, and there was no check at all: the
only size guard here caps the KV CONTEXT (checkCap, above), not the weights.

Keyed on two quantities WE compute — the model's own weight bytes and the machine's
physical RAM — never on the OS's account of what is free. Darwin's UBC reclaims under
pressure, so "available" reports what survived rather than what can be asked for; an
RSS-keyed ceiling once reported LESS memory at a known failure point than at baseline,
which is a guard that inverts exactly when it is needed.
G6 (docs/completed/task-gpu-paths-2026-09.md — "honoured or refused with numbers"): an explicit -ctx
above metalCtxCapMax cannot be honoured (a fixed-size kernel score buffer, not a tunable
budget) and must be a NAMED refusal, not folded into the generic "BuildResident declined"
swallow below (buildResident itself also calls resolveMetalCtxCap and would hit the exact
same error, but by then it's just another opaque build failure) — mirrors CUDA's own
errKVWontFit precedent (backend/cuda/backend.go): an operator's explicit request that cannot be
honoured gets a specific, propagated error naming the numbers, not a silent CPU fallback
indistinguishable from "this arch doesn't fit here at all".
```

## residentMemFraction

Moved from `backend/metal/backend.go` (the comment above `residentMemFraction`) on 2026-10-09.

```text
residentMemFraction is the share of physical RAM the WEIGHTS alone may occupy. The remainder
is not slack: the KV cache, per-layer scratch, the command buffers, and the rest of the system
all live in the same unified memory.

0.70 is set from ONE measured failure (11.28 GB of 16 GB = 70.5% thrashed to swap exhaustion)
and is therefore a threshold, not a curve — it is honestly a single point, and a machine that
would in fact have fit can override with GOINFER_NO_RESIDENT_MEM_GUARD=1 rather than be told
no by a number nobody has swept. What it must not do is silently pass the case it was written
for, which is why the bar sits just below that measurement rather than at a rounder 0.75.
```

## metalMemoryCeiling

Moved from `backend/metal/backend.go` (the comment above `metalMemoryCeiling`) on 2026-10-09.

```text
metalMemoryCeiling is S4 item 3 (task-never-swap-2026-09.md): the SINGLE arithmetic both
residentFitsMemory (the real load-time guard) and the registered "metal" memory probe
(decoder.Model.Plan's own view, above) now share, so the two can never disagree — the property
RegisterMemoryProbe's own comment already promised and, before this, did not fully keep: it
recomputed ram*residentMemFraction independently of residentFitsMemory's own copy of the same
formula, two copies that happened to agree only because neither had a second term yet.

Adds a SECOND bound from HostRAMAvailableBytes, min'd against the static 70% ceiling — so the
result can only get STRICTER than the static ceiling alone, never looser. This is deliberate:
darwin's UBC reclaim means "available" can look artificially GENEROUS under memory pressure (a
guard keyed on the live figure ALONE would invert exactly when it's needed — the same class of
mistake an RSS-keyed budget guard made elsewhere in this repo, reporting LESS memory at a known
failure point than at baseline), but min() can never make the COMBINED ceiling look artificially
SCARCE, because it only ever lowers what the static 70% already allowed — the one direction a
stricter-not-looser bound is safe to move in. live<=0 (no probe on this platform, or genuinely
unknown) leaves the static ceiling untouched, same as every other "unknown ⇒ proceed" case here.

ram==0 returns 0: every caller here already treats a zero budget from an unreadable hw.memsize
as "unknown", unchanged.
```

## metalMoESlotsRequest.cacheExperts

Moved from `backend/metal/backend.go` (the comment inside `metalMoESlotsRequest`) on 2026-10-09.

```text
M-13 (audit-metal-2026-09-12.md): --moe-cache-experts alone (no explicit --moe-cache-slots)
used to read as "0 ⇒ unpaged" here, so a user following the CLI's own advice for a
bigger-than-RAM MoE (26B/35B/gpt-oss-20b) got every-expert-resident anyway, which the memory
guard then declined to the CPU-staged path the peer-matrix row actually measured. CUDA
already auto-caps to free VRAM in this exact shape (MoECacheExperts set, slots unset); this
is Metal's twin.
```

## residentKVBytes

Moved from `backend/metal/backend.go` (the comment above `residentKVBytes`) on 2026-10-09.

```text
residentKVBytes is the resident KV cache's footprint: the resolved ctx cap × kvDim × 2 bytes
(f16 KV — the only path this backend ships; the f32 KV kernels exist but are compiled out,
backend/metal/model.go's kvF32 hardcoded false since the Gemma "crater" traced to BOS K/V, not
precision) × 2 buffers (K and V), summed per layer since a per-layer geometry family (Gemma 4)
varies kvDim between local and global layers — a single model-level figure would misprice
whichever shape isn't the majority. This is the dominant "scratch" term M-02 named as missing;
the many small per-model buffers (r.mq/r.gu/r.logits/etc, backend/metal/model.go) are each at most a
few hundred KB — elementwise or vocab/hidden-sized — and round to nothing beside it, the same
exemption ResidentWeightBytes' own doc comment already gives norms/biases.

Runs BEFORE buildResident (this is the pre-build guard), so there is no real *resident yet to
read ctxCap off of — resolveMetalCtxCap(m) is called independently here. An error (an explicit
ctx above metalCtxCapMax) is NOT this function's problem to report: residentFitsMemory's caller
(metalBackend.BuildResident) checks that specific case on its own, earlier and more clearly, so
this just falls back to metalCtxCapMax on error — a safe over-estimate for a guard whose whole
job is "don't under-count", never the thing that actually explains the refusal to the user.
```

## residentNeedBytes

Moved from `backend/metal/backend.go` (the comment above `residentNeedBytes`) on 2026-10-09.

```text
residentNeedBytes is the byte count residentFitsMemory judges against — split out from
residentFitsMemory so it can be unit-tested directly, without real RAM or a checkpoint large
enough to swing the guard's verdict.

M-02: this used to always be m.ResidentWeightBytes() — the UNPAGED number — even when the
caller had set GOINFER_METAL_MOE_SLOTS, so a model that fits fine under paging (a few GB) was
declined on the number it would need with every expert resident (tens of GB for a large MoE).
Reading the same knob buildResident is about to honor and asking for the PAGED estimate instead
fixes the audit's Qwen3.5-35B-A3B example without moving the guard itself — it still runs
before buildResident, on the byte count that will actually apply once paging is resolved.

M-02 (continued, 2026-09-09): the weight term alone under-counted by ~2x on a real GGUF/
safetensors load (docs/audit-2026-09-02.md's "~9 GB Q4_K_M GGUF... lands at ~18 GB anonymous"
example) because Metal's unified memory holds the quantized HOST WeightMat AND a freshly
re-packed device buffer for the same weights (decoder.Model.ResidentHostCopyBytes' own doc
comment). Genuinely paged experts are exempt (they stream, no host copy), which is why this
asks for the host-copy addend at the SAME slot count rather than assuming it doubles the whole
weight term. KV was entirely absent; residentKVBytes above closes that.
```

## metalDefaultKVSlots

Moved from `backend/metal/backend.go` (the comment above `metalDefaultKVSlots`) on 2026-10-09.

```text
metalDefaultKVSlots is how many resident KV slots Metal keeps when the count asked is the caller's default
(decoder.Options.ResidentKVSlotsDefault: serve without -kv-sessions), E-P09 of docs/audit-metal-2026-09-30.md. Each
slot's KV is resident from the first token on (T1.6: 4 slots cost 335 MB more than 1 on the 1.5B after one token,
though only slot 0 was written), so the default 4 cost about 224 MB on the 1.5B and 470 MB on the 7B over 2. Two
keep MC3's batched step (it needs 2 slots) and a second conversation's prefix; a third and fourth concurrent client
lose their own slot and their batching. -kv-sessions N still asks for N.
```

## residentMemoryDecline.moeHint

Moved from `backend/metal/backend.go` (the comment above `moeHint` in `residentMemoryDecline`) on 2026-10-09.

```text
M-13: name the actual escape hatch for an MoE model, not just the guard override — a model
with routed experts that doesn't fit resident may still fit PAGED, and the decline line
used to say nothing about how to reach that path.
```

## metalResident.checkCap

Moved from `backend/metal/backend.go` (the comment above `metalResident.checkCap`) on 2026-10-09.

```text
checkCap guards the resident KV allocation (C3). Every layer's cache is r.kc[l]/r.vc[l], sized
ctxCap()*kvDim, so kv_store writes absolute position p at kc[p*kvDim ...]; valid positions
are [0, ctxCap()). Writing past it is an out-of-bounds device write — on Metal's UNIFIED
memory that silently corrupts adjacent MTLBuffers (other models' resident weights), and once
nKeys > 4096 the attention kernel's `threadgroup float sc[4096]` overflows too. The decode loop
increments pos unbounded (a ≤cap prompt + a large max_tokens is enough), so refuse here; the
decode loop surfaces the error (model.go) and the caller can fall back to the staged path.
```

## metalResident.ForwardNoLogits

Moved from `backend/metal/backend.go` (the comment above `metalResident.ForwardNoLogits`) on 2026-10-09.

```text
ForwardNoLogits (decoder.ResidentPrefillKV) runs the token's forward to build ONLY its
resident K/V — skipping the final norm's LM-head dispatch, the ~1 MB logits readback, and any
softcap. residentPrefillSeed calls this for every prompt token but the last (audit-
metal-2026-09-12.md M-01): before this existed every sequential-prefill token on Metal paid the
full int8 LM head + a 608 KB readback for logits nobody read (233 MB/token on a 1.5B, 671 MB on
a Gemma-class vocabulary). The layer chain — hence the K/V written at pos — is identical to
Forward, so decode from the last prompt token is byte-identical.

Pipelined through the encode-ahead executor (ForwardEmbNoLogitsPipe) via a noHead bit on execJob:
overlaps token t+1's trunk encode with token t's GPU execution while skipping the LM head
dispatch and logits readback (~0.9 ms/token prefill latency recovery).

On a paged MoE (g4moe or generic moe) the executor's trunk encoder has no paged branch, so
ForwardEmbNoLogitsPipe runs the synchronous paged forward with its final norm and LM head skipped
(pagedNoHead): the same layers and K/V, without the head (task-m26-mac-2026-10.md).
```

## metalFastPrefillFloor

Moved from `backend/metal/backend.go` (the comment above `metalFastPrefillFloor`) on 2026-10-09.

```text
metalFastPrefillFloor is the PROMPT-LENGTH floor (whole prompt = startPos+M) below which
the f16-MMA batched pass declines and the sequential per-token loop runs instead. Lowered to
64 (2026-09-20, R3, docs/completed/red-october.md and docs/measurements/metal-prefill-floor-
2026-09-20.md): the §3.2 pooled gate SHIPS at K=64 alone (critA/B/C all true, S model) and at
K=64+128 pooled together, and the batched arm beats sequential on served TTFT by 3.83x at
K=64 and 4.66x at K=128 (bench_peer_prefill.py, now `repotool bench-peer-prefill`; three arms interleaved, n=6) — both well past
the >=2x ships band, not just the fidelity precondition. K=64 is the smaller of the two
registered candidates {64, 128}, so it is the new floor per the brief's own decision rule.
Previously lowered to 256 (2026-09-12, audit-metal-2026-09-12.md M-02).

16 since A-P02 (docs/completed/task-metal-audit-2026-10.md, graded 2026-10-04 against its pre-registration): the §3.2 pooled
gate SHIPS on the 1.5B with K = 16, 32, 48 and 64 pooled, and on each new cell alone, against CPU f32 references built
together; the pass beats the sequential loop 3.48x at K = 16 in-process (7 of 7 reps above the 1.5 bar; the 7B 2.52x).
GOINFER_METAL_FAST_PREFILL_FLOOR overrides it, 0 = no floor. A resident with the batched step keeps the exact step
below metalStepPrefillCeiling instead (promptStepOK).
```

## metalStepPrefillCeiling

A resident with the batched step runs a prompt that ends below this many tokens as exact decode rows on the step rather than on the
batched pass. The step is bit-identical to the sequential loop and the pass is not, so the step keeps every length where the pass is not
clearly faster. The pass itself is graded down to 16 tokens (`metalFastPrefillFloor`).

Whole call, step over pass, medians of 10 interleaved pairs, Apple M1 Pro, 16 GB, 2026-12-23, Qwen2.5-Coder int4. Above 1 the pass is
faster. At 24 tokens it won 10 of 10 pairs on the W4F16 lane, the default, and lost all 10 by 0.7% on W4A8; from 25 it won every pair.

| tokens | 1.5B, W4F16 | 0.5B, W4F16 | 1.5B, W4A8 |
|---|---|---|---|
| 16 | 1.10 | 1.19 | 1.02 |
| 17 | 0.84 | 0.95 | 0.84 |
| 20 | 0.91 | 1.04 | 0.98 |
| 24 | 1.07 | 1.18 | 0.99 |
| 28 | 1.26 | 1.40 | 1.30 |
| 31 | 1.38 | 1.52 | 1.30 |

The step pays for whole pieces of 8 rows and the pass for whole tiles of 16 or 32, so the ratio moves in stairs: the pass wins at exactly
16 tokens and loses again from 17. One bound at 24 keeps the exact path for the lengths in between.

On the q4k and int8 lanes the step costs more, so the pass is well ahead at every length from 17. Same machine, day and method, 10 of 10
pairs in every cell; int4mix was not timed.

| tokens | 0.5B, q4k | 1.5B, q4k | 0.5B, int8 | 1.5B, int8 |
|---|---|---|---|---|
| 17 | 1.94 | 2.56 | 1.95 | 2.16 |
| 20 | 2.12 | 2.96 | 2.18 | 2.48 |
| 24 | 2.56 | 3.48 | 2.51 | 2.88 |
| 28 | 2.97 | 4.11 | 2.99 | 3.41 |
| 31 | 3.27 | 4.51 | 3.23 | 3.71 |

At exactly 16 tokens, the floor, the native int8 step takes 2.41 times the pass on the 0.5B and 2.90 times on the 1.5B (same method, 10 of 10
pairs). q4k was not timed there.

What decides those lanes is fidelity, checked on both models at 16 to 28 tokens
(`docs/measurements/metal-short-prompt-q4k-int8-PREREGISTERED.md`):

- **Native int8 has no bound of its own:** the pass takes every prompt from the floor. It passed on both models, and it is closer to the
  f32-activation reference than the step (KL ratio 0.33 on the 0.5B, 0.57 on the 1.5B), because the step quantizes activations to int8 and
  the pass keeps them in f16.
- **q4k keeps 32** (`metalStepPrefillCeilingQ4KMix`): it passed on the 1.5B and missed the KL margin on the 0.5B.
- **int4mix keeps 32**: it was not checked.

## metalFastPrefillEnabled

Moved from `backend/metal/backend.go` (the comment above `metalFastPrefillEnabled`) on 2026-10-09.

```text
metalFastPrefillEnabled reports whether the batched f16-MMA prefill path is selected.

Default ON above metalFastPrefillFloor (16 tokens since A-P02; 64 from R3) since §3.2 gate (TestPrefillGateVsReference)
passed 2026-09-20 (S model, K=64/128 pooled and K=64 alone; see docs/measurements/metal-
prefill-floor-2026-09-20.md). GOINFER_METAL_FAST_PREFILL=0/false/off or
--exact-prefill to opt out.

	GOINFER_METAL_FAST_PREFILL  1 | true | on   on (even below the floor — for tests)
	                            0 | false | off  off (explicit opt-out; use --exact-prefill on the server)

The old GOINFER_METAL_BATCHED_PREFILL continues to work: =1 forces on, =0 forces off, unset defers to the default.
```

## metalAttnFAEnabled

Moved from `backend/metal/backend.go` (the comment above `metalAttnFAEnabled`) on 2026-10-09.

```text
metalAttnFAEnabled reports whether decode attention defaults to attention_fa (R2,
docs/completed/red-october.md) — the kvHead×split-gridded kernel, gated per layer by
canUseAttnFA (dense-GQA, hd=128, key count >= attnFADepthFloor). DEFAULT ON since
2026-09-21. The fidelity pass that admitted it (gate (3), docs/measurements/r2-attn-fa-rootcause-2026-09-21.md)
is VOID: its arms were contaminated by the executor's stale pre-encoded buffer and 4 of its 10 set-A references
did not match their prompts. Re-gated 2026-09-25 on set B under the owner's amendment
(docs/measurements/metal-decode-attn-fidelity-setb-PREREGISTERED.md): PASSES, with kernel error vs float64 ~3x below
the shipped kernel's (docs/measurements/metal-decode-attn-r17-2026-09-25.md). Since 2026-09-25 the first pass is the
R17 block kernel attention_fa_blk for GQA group sizes 6 and 7 (buildResident). The divergence that parked the Build
attempt was an end-to-end-logits instrument crossing one int8 rounding boundary, not a kernel defect,
and it is a real, deterministic 1.11-1.19x at depth (docs/measurements/r2-attn-fa-
speed-2026-09-21.md) — KILLED on the brief's own peer-parity band (needs >=60 tok/s at
depth 4000, measured 44.9), shipped anyway by owner decision as an incremental win. NOT
bit-identical to the shipped `attention` kernel (reduction/combine order differs by
design), so this moves argmax at the margin on some inputs (gate (3)'s own hard-flip
counts) and is a SECOND source of decode/ForwardN divergence on top of the pre-existing
one docs/spec/08-dspark-dflash.md already names (PrefillLast's f16-MMA activations) —
Metal spec-decode verify (P10) was already not a legal oracle for that reason and stays
so; nothing here newly breaks a path that was shippable before.

	GOINFER_METAL_ATTN_FA  1 | true | on    on (explicit; harmless, matches the default)
	                       0 | false | off  off (opt out; the shipped `attention` kernel only)
```

## metalFusedAttentionEnabled

Moved from `backend/metal/backend.go` (the comment above `metalFusedAttentionEnabled`) on 2026-10-09.

```text
metalFusedAttentionEnabled reports whether attention_prefill_fused (the simdgroup_matrix
flash-attention twin of attention_prefill, L2-Metal — docs/completed/task-prefill-gap.md §4) runs in
place of the exact scalar kernel. Default ON since §3 gate passed 2026-09-10 (S model, set B
decision cells K=256/512/1024 + K=3900 confirm; fused beat exact on all three pooled criteria —
see docs/measurements/prefill-l2-metal-fused-attn-2026-09-09.md §5). GOINFER_METAL_FUSED_ATTENTION=0
or --exact-prefill (which also covers metalFastPrefillEnabled) opts back to the exact kernel.
attention_prefill_fused also requires hd%8==0 && hd<=128 (ATTN_MAXHD in backend/metal/prefill.go) —
PrefillLast falls back to the exact kernel outside that range regardless of this flag.

	GOINFER_METAL_FUSED_ATTENTION  1 | true | on   on
	                               0 | false | off  off (explicit opt-out; use --exact-prefill on the server)
```

## metalResident.PrefillPath

Moved from `backend/metal/backend.go` (the comment above `ResidentQuant`, where it was glued to the wrong declaration) on 2026-10-09.

```text
PrefillPath (decoder.PrefillPathReporter) reports at load time whether this resident will use
the batched f16-MMA path. Default ON above metalFastPrefillFloor (16 tokens since A-P02, 64 from R3) since §3.2
gate passed 2026-09-20. The floor applies per-call; PrefillPath reports true iff the enabled
state AND arch both allow batching.
ResidentQuant (decoder.ResidentQuantReporter) is the precision this resident runs its weights at, when the decoder
cannot infer it: an int8 model on the native path (r.w8) runs at its own quant, where one on the int4 path is
re-quantized. "" leaves the decoder's label.
```

## metalResident.PrefillLast.cancel

Moved from `backend/metal/backend.go` (the comment inside `PrefillLast`, above its context check) on 2026-10-09.

```text
One pass, so one check: this backend ingests the prompt in a single command buffer and has no
inner loop to interrupt, so checking at entry is the only granularity there is. The decoder's
chunked prefill (serve -prefill-chunk) cuts a prompt only while another conversation is
decoding, so a lone long prompt is still one pass that cannot be cancelled midway; that needs
chunking inside PrefillLast, as cuda's prefillChunked does (A-D02, audit-metal-2026-09-30.md).
```

## metalResident.PrefillLast.default

Moved from `backend/metal/backend.go` (the comment inside `PrefillLast`, above the fast-prefill check) on 2026-10-09.

```text
Default on since the §3.2 gate passed on 2026-09-09 (S cells K=256/512/1024), above metalFastPrefillFloor: 16
tokens since A-P02 (cells K=16..64), 64 from R3, 256 before. GOINFER_METAL_FAST_PREFILL=0 or --exact-prefill opts
out.
```

## resident.prefillUnaligned

Moved from `backend/metal/backend.go` (the comment above `resident.prefillUnaligned`) on 2026-10-09.

```text
prefillUnaligned names the first reduction length the batched pass's GEMMs cannot take, or "" when every one is a multiple
of 32. gemm_w4f16_tile and its int8 twin stage K in slabs of 32 with no partial-slab handling (backend/metal/prefill.go). An int4
resident cannot violate it (int4Buf refuses K%32 != 0 at build), but a native int8 one can: glm-ocr-tiny (hidden 48, FFN
144) was admitted and read cosine 0.22 against the CPU (docs/completed/task-metal-pairwise-followups-2026-10.md, Part A).
Real checkpoints are 32-aligned; this keeps a model that is not on the sequential path instead of computing garbage.
```

## metalMRoPEPrefillOn

Moved from `backend/metal/backend.go` (the comment above `metalMRoPEPrefillOn`) on 2026-10-09.

```text
metalMRoPEPrefillOn and metalDeepstackPrefillOn turn S16's resident m-RoPE prefill on, for a turn without DeepStack sets
(Qwen2.5-VL; Qwen3.5+ is not claimed) and with them (Qwen3-VL). Off, an image turn takes the CPU prefill and the upload.
  - DeepStack (Qwen3-VL): ON since 2026-10-09 (owner). G-S16c real PASS through its sidecar on all four images over healthy
    text controls (0.87-0.95), the served comparison IDENTICAL, image-turn TTFT 8.25 -> 2.86 s (2.9x).
  - Without DeepStack (Qwen2.5-VL): ON since 2026-10-09 (owner). G-S16c and the served comparison passed (19.46 -> 5.73
    s). It was held for a text control that fell to -0.36, but that control's reference was W4A8, the less precise arm
    (docs/completed/task-metal-prefill-precision-2026-10.md). Against non-W4A8 references the image turns read even
    with the CPU prefill (mean 0.948 against weight-only int8) and closer to the same weights (0.990 against 0.977).

Tests set them.
```

## metalResident.HiddenLast

Moved from `backend/metal/backend.go` (the comment above `metalResident.HiddenLast`) on 2026-10-09.

```text
HiddenLast (decoder.ResidentHiddenLast) ingests a whole sequence starting at startPos and
returns the LAST position's hidden state after the model's final norm — the resident twin of
PrefillLast, but for embedding requests (G4, docs/completed/task-gpu-paths-2026-09.md) instead of
generation: it never runs the LM head. This runs the SAME per-token sequential kernels decode
uses — one forwardHiddenNoHead call per position. It does not match the CPU reference bit for
bit: the decode kernels round differently and forwardHiddenNoHead returns the int8-dequantized
activation. Measured against the CPU: cosine about 0.9991-0.9993 on gpt2
(hiddenlast_resident_parity_test.go, bar 0.998), and 0.99985 int4 against int4 on qwen3_5-tiny
with its adapter merged, 0.99998 without (prompthidden_resident_parity_test.go; F-D03,
audit-metal-2026-09-30.md). The cost is one
command-buffer submit per token (≈K × 13-18ms) instead of a single batched pass (≈1.8s for K=512).

N-25 (audit-metal-2026-09-12.md): unlike when this doc comment was first written, Metal's
batched (f16-MMA) PrefillLast is NOT declined by default for generation anymore —
metalFastPrefillEnabled() defaults true (§3.2 gate passed 2026-09-09) — so the fidelity bar
that justifies this sequential loop's cost for embeddings is already accepted for decode's own
output. The audit's suggested fix (PrefillLast's dispatch graph minus its last two dispatches —
the LM head + softcap — reused here) is a real, scoped lever, not a design question, but it is
its own parity-gated engineering task (a HiddenLast-batched path needs the same kind of S-cell
tolerance gate PrefillLast itself passed, verified against THIS function as the oracle) rather
than a same-sitting fix; left as follow-up work.
```

## metalResident.PrefillTailExact

Moved from `backend/metal/backend.go` (the comment above `metalResident.PrefillTailExact`) on 2026-10-09.

```text
PrefillTailExact (decoder.PrefillTailExact): a short PrefillLast continuing a prefix the pass prefilled reproduces the
cold pass bit for bit (TestPrefillLast_tailContinuationMatchesCold), and the routing (floor, step range) is on the
whole prompt's length. Proven for the dense and Gated-DeltaNet passes (TestMC5_prefillChunkInvariance,
TestDB01_chunkedPrefillMatchesWhole) and, since 2026-10-04, for the generic resident MoE's expert-major pass
(TestPrefillLast_tailContinuationMatchesCold_MoE: Mixtral, two Qwen3-MoE shapes and the Qwen3.5 MoE hybrid, tails of
1-33 rows). A paged Gemma 4 MoE's layer-major path is decode's kernels, so exact by construction; every other MoE shape
(paged generic, resident Gemma 4, gpt-oss) declines the pass, and its suffix runs the sequential loop as before.
```

## allKernels

Moved from `backend/metal/kernels.go` (the comment above `allKernels`) on 2026-10-09.

```text
allKernels is the full dense-decode-layer MSL kernel set in one library (W8A8 path —
W4A8 is validated separately; this proves ASSEMBLY, not the int4 packing again).

N-17 (audit-metal-2026-09-12.md): six of these kernels have no PRODUCTION pipeline —
gemv_w4a8_bias, gemv_w4a8_sa_amax, gemv_w4a8_sa_bk, gemv_w4a8_sa_qv, gemv_w8a8, rope2_kv — each
backs a dedicated micro-benchmark or recorded-negative regression test instead (profile_test.go,
batchk_test.go, sa_qv_fusion_test.go, gemv_test.go, rope2_kv_test.go respectively;
gemv_w4a8_sa_amax has no reference anywhere and is the one genuinely dead survivor of this
list — kept rather than deleted alongside it so its own history stays visible next to the
others, not because anything still needs it). None of these is "safe to delete because nothing
production calls it" — deleting one breaks the test that keeps its measurement/negative result
honest. A seventh, gemm_w4f16 (backend/metal/prefill.go, a genuinely dead duplicate of
gemm_w4f16_store with no reference anywhere, test included), was deleted outright.
```

## pagedProfile

Moved from `backend/metal/gemma4_moe.go` (the comment above `pagedProfile`) on 2026-10-09.

```text
pagedProfile decomposes the paged forward's per-token cost into ACTUAL GPU-busy time (per phase,
from the command buffer's GPU timestamps) vs wall time (GPU + submit/wait/encode coordination) vs
staging (the ensureResident pread body). It accumulates across calls; snapshot with PagedProfile()
and diff over a timed window. This is the DIRECT decomposition of "compute+coord" — not
total-minus-staging — so the ~70%-of-budget bucket is split into GPU execution vs host coordination.
```

## gemma4MoeKernels

Moved from `backend/metal/gemma4_moe.go` (the comment above `gemma4MoeKernels`) on 2026-10-09.

```text
Gemma-4 enable_moe_block (26B-A4B) MSL kernels — the parallel dense‖MoE FFN that the generic
moe.go path (Mixtral/Qwen/GLM shape) cannot express. Kept in their OWN file/const, concatenated
after moeKernels, so moe.go's audited MoE kernels are not touched — the same discipline as CUDA's
separate router_f32.cu (which exists so adding a kernel doesn't rewrite the audited moe.ptx).

The router-first step (9c Step 5a) added gemv_f32_f32. This block adds the remaining primitives
the parallel dense‖MoE forward needs — each verified in isolation against a CPU oracle before the
composition is wired (gemma4_moekernels_test.go), the same 2b→2c→2d order CUDA followed.
```

## gemma4MoeResident.paged

Moved from `backend/metal/gemma4_moe.go` (the comment above `gemma4MoeResident.paged`) on 2026-10-09.

```text
Synchronous paging (GOINFER_METAL_MOE_SLOTS=N>0): the full expert set doesn't fit resident, so
each layer keeps N experts in a slot pool and stages the routed top-k in per token. Off (all
experts resident) when slots==0. slotIdx is a [topK] device buffer, HOST-WRITTEN each token
with the POOL SLOT NUMBER holding each of the k routed experts (M-11, audit-metal-2026-09-12.md
— was idxZeros, always 0, back when each slot was its own single-expert Buffer object; now the
pool's storage is one contiguous per-field buffer, so which physical row holds a given expert
varies token to token and must be told to the kernel). The reused gemv_w4a8_moe(_wacc) kernels
read row slotIdx[slot] of the pool's contiguous buffer while still indexing rWgt by the
selection slot uSlot[j] — makes paged dispatch byte-identical to the stacked path (a slot's
bytes == the stacked buffer's rows for that expert). Fixed Buffer identity for the resident's
whole lifetime — only its CONTENTS change — which is what lets phase 2's encode be
value-independent (the actual point of this change: see expertpool.go's own doc comment).
```

## buildGemma4MoE.slots

Moved from `backend/metal/gemma4_moe.go` (the comment above the slot request in `buildGemma4MoE`) on 2026-10-09.

```text
Synchronous paging: --moe-cache-slots / GOINFER_METAL_MOE_SLOTS (deprecated fallback,
metalMoESlotsRequest) keeps only N experts/layer resident and stages the routed top-k in
per token (the only way the 26B's 11.96 GB expert set runs on a 16 GB Mac). N must be >=
topK (a token's own top-k must fit). N==0 / unset ⇒ all experts resident (the fitting
path + the paged≡non-paged parity reference). slotIdx (M-11) is host-written each token with
the pool slot holding each routed expert, so the paged expert GEMVs read the RIGHT row of the
pool's contiguous buffer while rWgt is still indexed by the selection slot (byte-identical).
```

## buildGemma4MoE.pread

Moved from `backend/metal/gemma4_moe.go` (the comment above the pread-staging setup in `buildGemma4MoE`) on 2026-10-09.

```text
Stage experts by pread'ing their nibbles straight into the slot buffers instead of a byte-copy
off the mmap. DEFAULT ON (cold A/B verdict: total 1892→1488 ms/tok, 0.53→0.67 tok/s, 1.26×;
major faults 92.8→0.0/stage — the mmap demand-fault page-in is gone). Needs a .giw-mmap'd model
(offsets are into that file); re-open it once, shared across layers. GOINFER_MOE_PREAD=0 opts out
(the mmap byte-copy baseline, kept for the A/B). If open fails or the model isn't .giw-backed,
buildGemma4MoELayer falls back to the byte-copy.
```

## buildGemma4MoE.nocache

Moved from `backend/metal/gemma4_moe.go` (the comment above the `GOINFER_MOE_NOCACHE` check in `buildGemma4MoE`) on 2026-10-09.

```text
GOINFER_MOE_NOCACHE=1: F_NOCACHE on the pread fd — reads bypass the unified buffer
cache. MEASURED AND DECLINED (cold A/B): NO effect — total 1535.3→1514.0 ms/tok
(−1.4%, noise), and RSS-after-build (3306→5095) and compute+coord (1032→1056) both
moved the WRONG way. The motivating cache-pressure hypothesis is refuted, AND its
evidence was a CONFOUND: the ~+2 GB RSS-after-build growth lands on whichever arm runs
SECOND, and RSS-after-build is sampled BEFORE the timed decode, so the pread cache flag
cannot cause it (ordering artifact). The pread win's +365 ms compute+coord displacement
remains UNEXPLAINED. Kept off by default, wired, so it isn't re-proposed.
```

## buildGemma4MoELayer.paged

Moved from `backend/metal/gemma4_moe.go` (the comment above the paged branch of `buildGemma4MoELayer`) on 2026-10-09.

```text
Paged: DON'T stack the experts (that is the 11.96 GB we can't afford). Build a bounded LRU
slot pool + a stage fn that reads expert e's W4A8 bytes straight from the bundle's mmap-backed
WeightMats on demand (int4DirectWords aliases the .giw). Per-expert buffer sizes come from
expert 0. The .giw expert weights MUST be int4-direct (group-32) for this zero-intermediate path.
```

## buildGemma4MoELayer.scales

Moved from `backend/metal/gemma4_moe.go` (the comment above the `stage` closure in `buildGemma4MoELayer`) on 2026-10-09.

```text
C-P01 (audit-metal-2026-09-30.md): each expert's f16 scales are read from its own WeightMat
(Int4ScalesF16), which a v14 metal or v15 .giw aliases from the mapping. This used to be a
build-time heap cache (N-20, which replaced a per-page-in f32→f16 conversion), holding the
same bits again: 1361 MB on the 26B, measured 2026-10-02 (T1.8).
```

## buildGemma4MoELayer.willneed

Moved from `backend/metal/gemma4_moe.go` (the comment above the pread-staging block in `buildGemma4MoELayer`) on 2026-10-09.

```text
MADV_WILLNEED over the routed experts' nibble spans before staging (was GOINFER_MOE_WILLNEED=1;
the switch was REMOVED 2026-09-24 — this record is what stays). MEASURED AND DECLINED (cold A/B, sudo purge between arms, 2026-08-03): it does NOT
help. major faults/stage ROSE 92.5→147.1 (readahead read MORE from disk, did not batch the
serial faults), and the staging-line drop (−775 ms) was an ATTRIBUTION SHIFT into the residual
compute+coord bucket (+700 ms), for a total move of 1851.8→1776.6 ms/tok (~4%, noise band).
WILLNEED targets fault LATENCY/overlap, but the bound here is fault COUNT, and darwin
MADV_WILLNEED on a span you touch immediately pays the read synchronously in the Advise call —
the synchronous per-layer Advise→copy path has no lead time to hide it behind (the routed
experts aren't known until phase-1 completes: the value-dependent seam). The extra faults are
consistent with prefetched pages being evicted under memory pressure before use (RSS fell
3369→2870 MB). It stayed wired, off, for a while so nobody re-proposed it without re-reading this;
the comment now does that job on its own.
Lesson: when you optimize a measured sub-bucket, the TOTAL is the gate — a residual bucket
absorbs displaced cost silently. See [[optimize-sub-bucket-total-is-the-gate]].
pread staging (GOINFER_MOE_PREAD=1): resolve each expert's nibble file offset within the .giw
mmap (pure pointer arithmetic, no page touch), then stage by pread'ing straight into the slot's
UMA words — zero mmap faults, one big sequential read per expert. The f16 scales are pread the same way
when every expert's lie in the mapping (a v14 metal or v15 .giw, C-P01), and copied from the WeightMat
otherwise (an older file's scales are converted onto the heap at load). Falls back to the
byte-copy path if the fd is absent or ANY expert's nibbles aren't .giw-mmap-backed (e.g. a
requantized HF load) — the offsets must all resolve for pread to be correct.
```

## buildGemma4MoELayer.stagePread

Moved from `backend/metal/gemma4_moe.go` (the comment above the `stagePread` closure body in `buildGemma4MoELayer`) on 2026-10-09.

```text
M-12 (audit-metal-2026-09-12.md), second half: gate|up and down are separate
buffers (pool.guW, pool.dW) — disjoint destinations, safe to pread concurrently
(same argument as moe.go's 3-way twin). Errors panic from THIS goroutine, not
the spawned ones, so BuildResident's recover() still sees them.

M-11: preadIntoPoolSlot, not preadIntoU32Buf(fd, s.guW, ...) — s.guW is a
Buffer.At()-offset VIEW, and preadIntoU32Buf's U32s() call ignores that offset
(expertSlot's doc comment), which would silently pread every expert into slot
0. preadIntoPoolSlot addresses the pool's base buffer by slot NUMBER instead.
```

## encodeGemma4MoEFFN

Moved from `backend/metal/gemma4_moe.go` (the comment above `encodeGemma4MoEFFN`) on 2026-10-09.

```text
encodeGemma4MoEFFN records Gemma-4's parallel dense‖MoE FFN for one layer, replacing the dense
gate/up/swiglu/down block. Unlike the generic encodeMoEFFN (one branch, wacc straight into the
residual), TWO branches run off the SAME post-attention residual h through THREE independent
normalizations, then join under a shared post-norm with a per-layer scalar. Mirrors
decoder/forward_gemma4_moe.go and backend/cuda/resident.go gemma4MoeMLP exactly:

	x1 = postFFN1( mlpDown( geluTanh(mlpGate·xd)·(mlpUp·xd) ) )   xd = preFFN(h)    [dense]
	rn = rmsnorm_nw(h); logits = RouterProjScaled·rn; idx,wgt = route; wgt *= perExpertScale[idx]
	x2 = postFFN2( Σ_j wgt[j]·expertDown_j( geluTanh(gu_j)·up_j ) ) xe = preFFN2(h) [MoE]
	h  = (h + postFFN(x1 + x2)) · layerScalar                                        [join]

h (r.x) is read THREE times and written only at the very end. The dispatch sequence is
value-independent (the top-k loop count is the model constant topK; each expert GEMV reads its
own rIdx slot at execution time), so the command buffer is static every token and the encode-
ahead executor still pre-encodes token t+1 while t runs (task-metal-moe.md).
This is the NON-PAGED path: encodeG4Phase2NonPaged reads the stacked all-E buffers
(ml.expGuW/expGuS/expDW/expDS), which stay zero-value once the layer is paged. forwardLogitsPaged
never reaches here for a paged layer (it tears the layer into encodeG4Phase1 + encodeG4Phase2Paged
around a host readback instead) — the panic below is a chokepoint against every OTHER caller of
encodeLayer (Forward, ForwardArgmax, forwardHiddenNoHead's encodeTrunkInto) reaching a paged layer
through the non-paged encoder and silently computing off zero-value weights instead of failing
(audit-metal-2026-09-12.md C-02).

FinishEncoding before the panic — see encodeMoEFFN's twin comment (backend/metal/moe.go): e already has
this layer's attention dispatches recorded, and Metal asserts on a command encoder released
without endEncoding.
```

## encodeG4Phase1

Moved from `backend/metal/gemma4_moe.go` (the comment above `encodeG4Phase1`) on 2026-10-09.

```text
encodeG4Phase1 is the value-INDEPENDENT head of the FFN: the dense branch (→g4x1) and the router
(→rIdx/rWgt device buffers), ending with the expert-branch input quant (preFFN2(h) → mq/mSc). In
the paged forward this is the first command buffer; the host then reads rIdx and stages the routed
experts before phase 2. Byte-identical to the old inline head (same dispatches, same order).
```

## forwardLogitsPaged

Moved from `backend/metal/gemma4_moe.go` (the comment above `forwardLogitsPaged`) on 2026-10-09.

```text
forwardLogitsPaged is the SYNCHRONOUS expert-paging decode: the reference implementation that lets
the 26B (11.96 GB experts) run on a 16 GB Mac. Per layer, dense layers encode in one command
buffer; a paged Gemma-4 MoE layer is torn at the router (the value-dependent seam Step-0 priced at
+43%): [attention + dense + router] → submit+wait → read rIdx → stage the routed top-k into the
layer's LRU slot pool → [experts-from-slots + join] → submit+wait. Assumes the caller filled r.x
with the embedding and holds the OS thread (ForwardEmb does both).
```

## forwardLogitsPaged.recover

Moved from `backend/metal/gemma4_moe.go` (the comment above the deferred recover in `forwardLogitsPaged`) on 2026-10-09.

```text
The pread staging closure (stagePread) and the per-token MustBuf allocations panic on a
transient .giw read error or OOM — deep inside expertPool.ensureResident, at DECODE time, where
no recover otherwise exists (buildResident's is build-scoped). A single external-volume hiccup on
the flagship 26B paged path would kill the whole server mid-token. Convert the panic to execErr
so the metalResident adapter surfaces a failed request and drops the stale logits, rather than
crashing the process (audit R-02; same runtime-abort discipline as C-09).
```

## forwardLogitsPaged.abort

Moved from `backend/metal/gemma4_moe.go` (the comment inside the deferred recover in `forwardLogitsPaged`) on 2026-10-09.

```text
Accepted bounded side-effects on this rare abort path (audit F-06): the in-flight
encoder is left un-ended (a small native cb/pool leak) and a slot's stale slotExpert tag
may cost one spurious re-stage on a later eviction. Both are perf-only and bounded by the
abort count. We deliberately do NOT drain/End the live encoder here: the path mixes
Begin() (own autorelease pool) and BeginNP() (nil pool, shared arp), so a blind
DrainPool/End would nil-panic or commit a half-encoded command buffer — worse than the leak.
```

## forwardLogitsPaged.split

Moved from `backend/metal/gemma4_moe.go` (the comment above the `GOINFER_MOE_PROF_SPLIT` read in `forwardLogitsPaged`) on 2026-10-09.

```text
GOINFER_MOE_PROF_SPLIT: split each End() into commit() vs waitUntilCompleted() to locate the
~15 ms/boundary overhead (vs Step-0's 0.213 ms). Needs BeginNP (no per-call autorelease pool) +
one long-lived pool drained per token, so the sub-steps can be called individually and the drain
isn't per-boundary — which ALSO discriminates mechanism 2 (per-CB autorelease churn): if this
path's per-boundary cost is much lower than the default End() path, the per-CB pool was the cost.
```

## g4PrefetchOn

Moved from `backend/metal/gemma4_moe.go` (the comment above `g4PrefetchOn`) on 2026-10-09.

```text
g4PrefetchOn guesses a paged Gemma 4 MoE layer's experts from the layer before it and reads the misses in the
background (lever 3, docs/completed/task-m26-mac-2026-10.md): phase 1 of layer l also runs layer l+1's router on layer l's
residual, the host starts reading those experts into layer l+1's pool, and the reads overlap the GPU's phase 2 of l and
phase 1 of l+1. The true router still picks; a wrong guess costs an evicted slot, never a wrong bit. OFF: on M26 at
24 slots it read 0.894x a token guessing all 8 experts (43% of guesses used) and 0.947x guessing the top 2 (60%), 0
of 9 reps above 1 each: the extra reads compete with demand reads on the SSD (docs/completed/task-m26-mac-2026-10.md,
"Lever 3"). Kept, gated bit-exact, for a better guess.
```

## weightAlias

Moved from `backend/metal/alias.go` (the comment above `weightAlias`) on 2026-10-09.

```text
S6 (docs/completed/task-never-swap-2026-09.md): a dense int4 weight is copied twice at build — the
.giw's mapping → a heap []uint32 → a StorageModeShared MTLBuffer — and the MTLBuffer copy is the
~2.5 GB IOAccelerator dirty term of a Metal M26 load. weightAlias replaces the second copy for a
canonical int4 array that lives in the mapping: it wraps the array's pages in a no-copy MTLBuffer
(newBufferWithBytesNoCopy) and binds the array at its offset inside that window, so the GPU reads the
nibbles straight out of the page cache. Nothing else changes: same bytes, same kernels, same bind
order — only who owns the memory.

One buffer per tensor, over the page-aligned window that encloses it (Model.MmapAliasWindow), rather
than one over the whole mapping: a 16 GB .giw exceeds a 16 GB Mac's MTLBuffer size limit, and a
window per tensor needs no page padding in the file (v12 already 16-byte-aligns every array, which is
all the kernels' vector loads need). Scales alias too when the file carries them as f16 (weights format
v14, -target metal); an older file stores only f32, so its scales are converted into a small buffer
(~1/8 of the nibble bytes) and the banner says so.

WHAT THE ALIASED PAGES ARE (measured, docs/measurements/s6-alias-2026-09-24.md, "MAP_SHARED"): IOKit wires a
no-copy buffer's pages with write intent. Over a MAP_PRIVATE mapping that makes every GPU-read page a wired
ANONYMOUS copy-on-write copy — the 1.5B served one request with +40,430 COW faults for 625 MB aliased — so
aliasing saved nothing, and fork() then copied the whole mapping (the M26 collapse). decoder.Load therefore
maps a .giw MAP_SHARED on darwin (decoder/giwmap_darwin.go): the GPU reads the file's own page-cache pages
(+132 COW faults, background), wired only while a command buffer uses them, and a fork is cheap.

ON BY DEFAULT since 2026-09-24, on the owner's decision after S6's gates (docs/measurements/s6-alias-2026-09-24.md):
logits byte-identical on the 1.5B/7B and all 23 resident fixtures, decode within 3% at depth 128 and 2048, and
Close ordering. Not every gate read as passed: the footprint gate read NOT MET, and when its dense-term condition
was later met the process was still about 60 MB over the bar read literally; the memory-hog arm ran on the 7B
only, not the M26; and M26 decode was not resolvable at the record's n (F-D02, audit-metal-2026-09-30.md). GOINFER_METAL_ALIAS=0 turns it off: this type is
then nil and int4Buf is byte-for-byte the copy path.
```

## newWeightAlias

Moved from `backend/metal/alias.go` (the comment above `newWeightAlias`) on 2026-10-09.

```text
newWeightAlias returns an aliaser for any model backed by a .giw mapping unless GOINFER_METAL_ALIAS=0.
Any other value — unset, "1", or "force" (from scripts written while it was opt-in, and while a size
guard existed) — leaves it on. A .gguf or safetensors load has no .giw mapping and never aliases.

There is deliberately no size limit. One existed from 2026-09-24 until the same day: on gemma4-26b the
aliased arm paged the whole server out at its first request, 3 of 3 times. The cause was not aliasing's
memory but fork(): a fork while Metal had any page of the MAP_PRIVATE mapping wired copied the entire
15 GB mapping, and the swap guard forked every 2 s. decoder.Load now marks the mapping VM_INHERIT_NONE and
the guard reads swap with a bare sysctl; with both, four interleaved M26 arms (two aliased) ran clean with
swap flat (docs/measurements/m26-alias-fork-collapse-2026-09-24.md).
```

## weightAlias.int8Codes

Moved from `backend/metal/alias.go` (the comment above `weightAlias.int8Codes`) on 2026-10-09.

```text
int8Codes is nibbles for an int8 (W8A8) matrix: its codes are one contiguous array in the .giw, 16-byte
aligned since weights format v12, and the kernels read them as the same signed bytes, so they can be bound
in place exactly like int4 nibbles. On the 7B this is the LM head: 519.8 MB of the 911 MB the Metal build
still copied after int4 aliasing (measured with a per-caller buffer ledger, 2026-09-24).
```

## gumbelMSLKernels

Moved from `backend/metal/gumbel.go` (the comment above `gumbelMSLKernels`) on 2026-10-09.

```text
gumbelMSLKernels — device-side temperature-only sampling by Gumbel-max, the Mac half of R7b
(docs/completed/red-october.md). Port of backend/cuda/gumbel.cu and backend/webgpu/gumbel.go (WGSL) — read either
first; this mirrors their structure kernel-for-kernel over MSL's own constraints, checked
directly against the Metal Shading Language Specification (2026-06-04 rev), not assumed:

  - MSL HAS NO log1p. It does not appear anywhere in Table 8.1 or 8.2's function lists (the
    complete standard math function set), unlike CUDA's log1pf. So the small-w branch below
    uses the SAME 12-term Taylor polynomial backend/webgpu/gumbel.go's WGSL kernel already uses (w < 0.25:
    -w*p(w), computed directly from w, never forming 1-w) — for the same reason WGSL needed it:
    computing 1.0-w in f32 for w below ~6e-8 rounds EXACTLY to 1.0 (below f32's representable
    ULP spacing near 1), losing the input entirely regardless of which log variant runs on the
    result afterward. That is a cancellation problem in the subtraction, not a log-accuracy
    problem, so a more-accurate log alone cannot fix it — only avoiding the subtraction does.
  - Unlike WGSL, MSL natively supports 64-bit unsigned integers (ulong, Metal 2.4+; this
    library already targets MSL3_1), so Philox's mulhi is a direct 64-bit multiply + shift —
    the same computation decoder.philox4x32 does in Go — not WGSL's 16-bit-limb reconstruction.
  - precise::log is used for the w >= 0.25 branch and the h >= 2^31 branch. Table 8.1 (accuracy
    with fast math off, i.e. what metal::precise selects) gives log <= 4 ulp for any x > 0;
    Table 8.2 (fast math, the library-wide default here — backend/metal/model.go's preciseMathCompile
    defaults to false / CompileLibrary, not CompileLibraryPrecise) gives only "absolute error <=
    2^-21 near x=1, else <= 3 ulp" — the same weak near-1 guarantee WGSL's own comment already
    flags. Verified against the spec's actual tables, not assumed to match WGSL's.
  - NO FMA IN THE KEY. #pragma METAL fp contract(off) brackets both kernels below. The spec
    states the library's default (fast) contraction fuses a*b+c ACROSS STATEMENTS, not only
    within one expression (a scale-then-add pair of separate statements is exactly the case
    "fast" is documented to still fuse) — so writing the multiply and add as two statements,
    the way decoder.gumbelKey's explicit float32(...) casts do on the host, is NOT on its own
    sufficient here. The pragma is the documented mechanism to forbid contraction at exactly
    this kernel's scope without recompiling the whole allKernels library under
    CompileLibraryPrecise (backend/metal/model.go), which would also change every other kernel's bits
    and timing — not what a two-kernel addition should do. Restored to `fast` immediately after
    the second kernel so nothing else in allKernels is affected.

TWO KERNELS, matching CUDA/WGSL: gumbel_stage1, one thread per group of 4 vocabulary entries
(one Philox call, four keys), threadgroup-level argmax reduction, one (key, index) pair per
threadgroup. gumbel_stage2, one threadgroup reduces those into the final id. Ties go to the
LOWEST index (strict >), as on the host and every other backend.

THREADGROUP MEMORY LAYOUT. DispatchTG takes one byte count for one [[threadgroup(0)]] pointer,
so a (key, index) pair cannot use two separately-typed threadgroup arrays the way a plain CUDA
__shared__ pair can. Each slot t packs its key at shm[2t] and its index bit-reinterpreted via
as_type<float> at shm[2t+1] — the same bit-reinterpretation WGSL's own kernel already relies on
(bitcast<f32>(prm[1]) for invT), not a raw pointer cast between element types.
```

## Removed tracker labels and short history (metal-wM2)

Comment lines the diet cut down to their contract (a tracker id, a date or a one-clause history), from `backend/metal/backend.go`, `backend/metal/gemma4_moe.go` and `backend/metal/alias.go`, on 2026-10-10. Each is the old text at its old line, verbatim; the surviving comment says what the code does.


### backend/metal/backend.go, before `var metalCtxCeiling sync.Map // *decoder.Model -> int`

```text
metalCtxCeiling is S18's context ceiling per model (docs/completed/task-multimodal-support-2026-10.md, "S18 on the Mac"):
what shrinkCtxToFit lowered an unpinned resident context to, read by resolveMetalCtxCap. A map keyed by the model, so
the decoder keeps no backend state.
```


### backend/metal/backend.go, before `budget := metalMemoryCeiling(ram)`

```text
S4 item 3: the SAME combined ceiling the registered "metal" memory probe reports to
decoder.Model.Plan, so the two can never disagree.
```


### backend/metal/backend.go, before `fastOnce sync.Once`

```text
fast is the batched-prefill decision, made ONCE per resident on first use: the
GOINFER_METAL_FAST_PREFILL env var used to be re-read on every prefill call, so a change to
the process environment mid-serve silently switched a loaded model's kernels. Lazy (not set at
build) so a resident built as a struct literal in a test gets the same default a real one does.
```


### backend/metal/backend.go, before `func (a *metalResident) ctxCap() int {`

```text
ctxCap is this resident's resolved KV capacity — a.r.ctxCap when a real *resident exists, else
metalCtxCapDefault. The fallback matters for TestMetalResidentCheckCap (backend/metal/resident_cap_test.go),
which deliberately constructs a zero-value &metalResident{} (r == nil) to test checkCap/ContextCap as
pure logic with no Metal device — that test predates G6's per-build ctxCap and is meant to keep
working unmodified against "the historical constant" semantics, so a nil/zero r reads as "no
explicit request was ever resolved here", not as 0.
```


### backend/metal/backend.go, before `a.Reset()`

```text
Fresh sequence: re-zero any Gated-DeltaNet state before it carries over from a prior
Generate on this resident (audit C-01's CUDA analogue). No-op for every other family.
```


### backend/metal/backend.go, before `}`

```text
return nil, err // C-09: a command buffer aborted — surface it, do NOT return stale logits
```


### backend/metal/backend.go, before `func (a *metalResident) SampleAvailable() bool { return a.r != nil && a.r.Sample`

```text
SampleAvailable/ForwardSample (decoder.ResidentSample, R7b Mac half — gumbel_sample.go) delegate
straight to *resident: this wrapper adds no logic of its own here, but the methods must exist on
*metalResident (not just *resident) because *decoder.Model.resident holds a *metalResident, and
Go does not promote a NAMED field's (a.r) methods the way an embedded one would — see this
struct's own field comment and every other delegating method below it.
```


### backend/metal/backend.go, before `}`

```text
return a.r.takeExecErr() // C-09: a command buffer aborted — surface it
```


### backend/metal/backend.go, before `}`

```text
return true // §3.2 gate passed 2026-09-09 (S cells K=256/512/1024); floor lowered to 64 2026-09-20 (R3)
```


### backend/metal/backend.go, before `}`

```text
return true // default ON 2026-09-21 (R2) — see the doc comment above
```


### backend/metal/backend.go, before `}`

```text
return true // §3 gate passed 2026-09-10 (S set B decision cells K=256/512/1024 + K=3900 confirm)
```


### backend/metal/backend.go, before `if a.emodelBatched() && a.fastPrefill() && startPos+len(embeddings) >= metalFast`

```text
4b (docs/completed/task-m26-mac-2026-10.md): a paged Gemma 4 MoE (M26) takes no batched pass; its prompt runs layer by
layer on decode's own kernels, bit-identical to the sequential loop, so neither the floor nor --exact-prefill
applies. Behind g4LayerMajorOn until graded.
S9 step 2: an E-model prompt at or above the floor takes the batched pass when it is on; below the floor, or on any
decline, the layer-major pass below runs it as before.
```


### backend/metal/backend.go, before `promptLen := startPos + len(embeddings)`

```text
FLOOR: below metalFastPrefillFloor no decision cell has passed, so the batched pass declines there; the lowest that
passed is K=16 (the floor's own doc comment). E-P01: a resident with the step kernels runs a prompt that ends below
max(floor, metalStepPrefillCeiling) as decode rows on those kernels instead: the sequential loop's bits, faster
than the pass there (promptStepOK).
```


### backend/metal/backend.go, before `func (a *metalResident) PrefillImageLast(ctx context.Context, embeddings [][]flo`

```text
PrefillImageLast (decoder.ResidentImagePrefill; S17's Metal image prefill, docs/completed/task-multimodal-support-2026-10.md) is
the batched f16 pass over an image turn's spliced embeddings with the image block [imgStart, imgEnd) attending
bidirectionally (attention_prefill_img), as CUDA's PrefillImageLast and the CPU's prefillLogitsVL. The whole prompt in one
pass, never chunked across the block. It takes the plain uniform pass only: a Gemma 4 E-model (its rows carry per-layer
inputs this route does not build), a layer-major family or a recurrent hybrid declines, and the decoder then takes its
CPU-prefill and upload bridge, unchanged.
```


### backend/metal/backend.go, before `if a.r.kvI8 {`

```text
The f16 MMA prefill kernels implement a dense gated FFN (SiLU or GeGLU, G8) out of
L.guW/L.dW with per-layer rope/window, per-head QK-norm, and Gemma's sandwich norms, and
(G8 MoE half) a generically-shaped gated-SwiGLU MoE FFN — expert-major by default, the
per-token decode MoE chain row by row with GOINFER_MOE_EXPERT_MAJOR=0 (prefill.go) — but
NOT per-layer-varying attention geometry (dense Gemma 4's local/global head_dim split;
prefillOK's own per-layer-geometry guard, backend/metal/model.go) or Gemma 4's enable_moe_block
variant (residLayer.g4moe, a third FFN shape this path never reads; explicitly excluded
via HasGemma4MoEResident regardless of per-layer geometry). Any of these declines here,
and the caller re-runs the prompt through the (correct) sequential Forward loop.
```


### backend/metal/backend.go, before `if startPos < 0 || len(embeddings) == 0 || startPos+len(embeddings) > a.ctxCap()`

```text
startPos < 0 would wrap to a huge uint32 and make kv_store_f16 write far out of bounds — on
UMA that silently corrupts adjacent buffers (audit R-27). The decoder never passes one (it passes 0,
a reused prefix's length, or a chunk's offset; F-G01), but the guard is cheap.
```


### backend/metal/backend.go, before `if a.r.prefillExactAttn() && startPos+len(embeddings) > prefillExactAttnMaxKeys `

```text
F-C02: the exact attention kernel (no fused kernel for this head dim, or fused attention off) holds at most
prefillExactAttnMaxKeys scores; the sequential path's decode kernels tile theirs.
```


### backend/metal/backend.go, before `if startPos == 0 {`

```text
A fresh sequence (startPos 0) starts a Gated-DeltaNet hybrid's recurrent state from zero, as Forward(pos 0) does: the
pass continues whatever conv window and state the resident holds (D-B01), which for a continuation is the point and
for a new prompt would be the previous sequence's. A no-op for every other family.
```


### backend/metal/backend.go, before `var logits []float32`

```text
ensurePrefill's compile panic and the ~24 per-call MustBuf OOM panics fire HERE, at request
time, with no recover of their own (buildResident's is build-scoped). A transient OOM would kill
the server; recover into an error so the request fails and the caller falls back to sequential
decode (audit R-23; B-10 class).
```


### backend/metal/backend.go, before `if a.r.prefillResidNonFinite {`

```text
S17 (docs/completed/task-multimodal-support-2026-10.md): the f16 residual overflowed. The head reads the NaN row as
finite zeros, so the logit check below cannot see it.
```


### backend/metal/backend.go, before `if i := firstNonFinite(logits); i >= 0 {`

```text
A-C02 (docs/audit-metal-2026-09-30.md): the batched pass carries f16 activations, which a checkpoint the
graded models never exercised could overflow; the sequential decode kernels carry f32. A non-finite logit
declines, so the decoder re-runs the prompt sequentially, which rewrites every K/V row this pass wrote. The
scan is about 0.05 ms at a 152k vocabulary.
```


### backend/metal/backend.go, before `if (a.r.g4moe != nil && a.r.g4moe.paged) || (a.r.moe != nil && a.r.moe.paged) {`

```text
forwardHiddenNoHead's trunk encoder (encodeTrunkInto → encodeLayer) has no paged branch — only
Forward's dispatch to forwardLogitsPaged/forwardLogitsMoEPaged does — so on a paged MoE it would
bind the zero-value stacked expert buffers and return a finite garbage hidden state with no
error (audit-metal-2026-09-12.md C-02). Decline instead: decoder.Model.HiddenLast treats a
resident decline as "no resident backend for this request" and falls through to the CPU path,
exactly like an OOM or cap decline does (decoder/embed.go:Model.HiddenLast).
```


### backend/metal/backend.go, before `if err := ctx.Err(); err != nil {`

```text
G18: an abandoned client otherwise leaves the whole sequence streaming through the
device with nothing watching — same discipline as residentPrefillSeed's sequential loop.
```


### backend/metal/backend.go, before `}`

```text
return nil, err // C-09: a command buffer aborted — surface it, do NOT return a stale/zero vector
```


### backend/metal/backend.go, before `}`

```text
return nil, err // C-09: a command buffer aborted; never return a stale residual
```


### backend/metal/backend.go, before `}`

```text
return nil, err // C-09: a command buffer aborted — surface it
```


### backend/metal/gemma4_moe.go, before `paged   bool`

```text
fence                         *pagedFence // M-11 / C-B03 (paged_fence.go); nil unpaged or where MSL 3.2 does not compile
```


### backend/metal/gemma4_moe.go, before `wg.Add(2)`

```text
if scalesInFile { // C-P01: the scales are four more disjoint destinations' worth of the same argument
```


### backend/metal/gemma4_moe.go, before `rp := pos`

```text
N-48 (docs/audit-2026-09-10.md): setPos, not a direct uPos/uNKeys write — same gap as
backend/metal/moe.go's paged path, see its own comment there.
```


### backend/metal/gemma4_moe.go, before `var arp ARPool`

```text
async := pagedAsyncPhase2On && !split // M-11: phase 2 committed, not waited (pagedAsyncPhase2On)
```


### backend/metal/gemma4_moe.go, before `return`

```text
r.recordExecErr(e.Err()) // C-09: catch an abort in any paged per-layer submit
```


### backend/metal/gemma4_moe.go, before `var seq uint32`

```text
fenced := g.fence != nil && async // M-11 / C-B03: the route mirrored and fenced, the host spins (paged_fence.go)
```


### backend/metal/gemma4_moe.go, before `slots := L.g4moe.pool.ensureResidentBatch(ids)`

```text
M-12 (audit-metal-2026-09-12.md): stage every miss in this token's top-k concurrently
instead of one pread at queue depth 1 per expert — see ensureResidentBatch's own doc
comment for why this is safe.
```


### backend/metal/gemma4_moe.go, before `gIdx := g.slotIdx.U32s()`

```text
M-11: tell the GPU which pool row holds each routed expert — a small host→device write,
not a re-encode. slotIdx replaces the old idxZeros (see gemma4MoeResident's doc comment).
```


### backend/metal/gemma4_moe.go, before `e2.UseResidencySet(r.residency)`

```text
if r.residency != (ResidencySet{}) { // M-14: per-encoder attach, phase 2 only
```


### backend/metal/alias.go, before `return int4Concat(d, wms...)`

```text
if w.Cols()%32 != 0 { // int4Concat owns the K%32 panic (audit M-10)
```


### backend/metal/alias.go, before `func (a *weightAlias) summary() string {`

```text
summary is the banner line S6 asks for: the number a user would otherwise never see — how much of the
weights is served from the file and how much the build still copied into anonymous memory — plus, for a
file whose int4 scales are not in the layout Metal binds, what to do about it. Since weights format v15 every
bundle stores binary16 scales, but only a -target metal bundle (kind 7, and fused groups) lays them out to be bound,
so a v15 file for another target is converted too (F-D02, audit-metal-2026-09-30.md).
```

## TestAttentionPrefillFused_ctxCapNotMultipleOf8

Moved from `backend/metal/attention_prefill_fused_cachepad_test.go` (the comment above `TestAttentionPrefillFused_ctxCapNotMultipleOf8`) on 2026-10-09.

```text
TestAttentionPrefillFused_ctxCapNotMultipleOf8 gates C-01 (audit-metal-2026-09-12.md):
attention_prefill_fused's key loop reads whole 8-row simdgroup tiles and masks the ragged
remainder AFTER the load, so a resident cache built for a ctxCap that is NOT a multiple of 8
can have its last, ragged tile read past kc/vc's actual allocated end when nKeysMax reaches
that cap exactly. The fix (backend/metal/model.go buildResident) rounds the kc/vc ALLOCATION up to a
multiple of 8 rows while leaving r.ctxCap itself (the checked, user-visible capacity) alone.

This asserts the allocated BYTE LENGTH directly (Buffer.Len(), the logical size passed to the
allocator) rather than trying to observe the OOB read's effect on output: a first attempt at
this test drove PrefillLast right up to the ctxCap=37 boundary and compared logits against the
sequential-Forward reference, and it passed identically with the fix reverted — Metal's actual
buffer backing is page-rounded (16 KB on Apple silicon) regardless of the requested length, so
a 37-row and a 40-row request for a buffer this small land on the exact same physical
allocation and the "OOB" read is silently in-bounds either way. Buffer.Len() reports the
LOGICAL length the caller asked for, not the physical rounding, so it is the only reliable way
to see this fix take effect — the same "prove the gate can go red" discipline this repo's other
gates are held to (CLAUDE.md).
```

## TestOlmo3ResidentSmokeMetal

Moved from `backend/metal/olmo3_resident_smoke_test.go` (the comment above `TestOlmo3ResidentSmokeMetal`) on 2026-10-09.

```text
TestOlmo3ResidentSmokeMetal and TestOlmoHybridResidentSmokeMetal are G5's FeatPostOnlyNorm +
FeatQKNormWhole row (docs/completed/task-gpu-paths-2026-09.md) smoke gates: the model actually goes
resident and produces finite, non-degenerate output.

DELIBERATELY NOT a resident-vs-CPU cosine floor — same finding G5 rows 1-2 already recorded for
their own seeded/synthetic tiny fixtures (testdata/olmo3-tiny, testdata/olmo_hybrid-tiny are
both "seeded" per their own pin_*.py scripts, same pattern). This feature has no new pure-Go
formula the way FeatNoPE/FeatAttnTemp did, so the real correctness gate is one level lower:
TestQKNorm_wholeVector (qknorm_whole_test.go) proves the whole-vector qk_norm DISPATCH GEOMETRY
directly against the real production kernel with an exact per-component comparison (no GPU
quantization noise at all in that path) — the strongest evidence this row has. The postOnly
pre-norm skip (quant_vec instead of rmsnorm_quant) reuses an already-proven, unmodified kernel
(ctx-before-o-proj already dispatches it), so its own correctness rests on that kernel's
existing coverage plus this smoke test's admission-and-no-NaN check.
```

## TestPrefillLast_startPosGreaterThanZero

Moved from `backend/metal/prefill_startpos_test.go` (the comment above `TestPrefillLast_startPosGreaterThanZero`) on 2026-10-09.

```text
TestPrefillLast_startPosGreaterThanZero gates G-08 (audit-metal-2026-09-12.md): the §3.2 pooled
gate (prefill_gate_ref_test.go) only ever calls PrefillLast(embs, 0) — every resident-prefix-
reuse turn (decoder/model.go's residentPrefillSeed, `from` — an agent loop continuing from an
already-resident prefix, the peer matrix's own headline workload) calls it with startPos > 0,
and the fused kernel's startPos/uMReal masking (attention_prefill_fused's nKeysMax computation)
has no coverage at that shape outside one synthetic hd=64 unit case.

A focused correctness check on the tiny synthetic fixture, not a change to the pooled gate's
own carefully pre-registered statistics (decisionKs/confirmKs, the critA/B/C formulas) — G-08's
own confidence is "plausible, coverage gap, no defect shown", and this closes the gap without
risking the established methodology those formulas represent. Builds the SAME shared KV prefix
[0,from) on two residents via Forward (bit-identical by construction — same sequential path),
then diverges: one continues the reference way (Forward, one token at a time) through [from,K);
the other takes the SAME suffix through PrefillLast(embs[from:], from) — the exact code path
G-08 flags as uncovered. Compares the two residents' final logits at position K-1.

The fixture's head dim is 16, so PrefillLast runs attention_prefill_fused here. At head dim 128 production runs
attention_prefill_steel, which TestAttentionPrefillSteelMatchesFloat64 checks at startPos > 0 (F-G01).
```

## TestResidentNeedBytes_honorsPagingSlots

Moved from `backend/metal/resident_memguard_test.go` (the comment above `TestResidentNeedBytes_honorsPagingSlots`) on 2026-10-09.

```text
TestResidentNeedBytes_honorsPagingSlots is M-02's gate for the actual wiring gap: reverting
residentNeedBytes to always call ResidentWeightBytes() (the pre-fix behavior) compiles clean
and TestMetalMoESlotsFromEnv above still passes, because that test only exercises the parsing
function in isolation — it never proves the guard USES what it parses. This does, by loading a
real (tiny) MoE checkpoint and comparing residentNeedBytes' output against
ResidentWeightBytes/ResidentWeightBytesPaged/ResidentHostCopyBytes/residentKVBytes directly,
with no real RAM or a checkpoint large enough to swing residentFitsMemory's verdict required.

2026-09-09 (M-02 continued): residentNeedBytes gained two more additive terms (the host-copy
addend and KV bytes) beside the paged-weight term this test originally gated alone — so "==
unpaged weight bytes" is no longer residentNeedBytes' own contract; the assertions below add
the SAME two terms back in, computed independently via the public accessors, so this still
catches a regression in the paging wiring specifically without needing to be rewritten every
time another additive term is found.
```

## TestSmolLM3ResidentSmokeMetal

Moved from `backend/metal/smollm3_resident_parity_test.go` (the comment above `TestSmolLM3ResidentSmokeMetal`) on 2026-10-09.

```text
TestSmolLM3ResidentSmokeMetal is G5's FeatNoPE row (docs/completed/task-gpu-paths-2026-09.md) smoke
gate: the model actually goes resident and produces finite, non-degenerate output when its
LAST layer is NoPE (testdata/smollm3-tiny's no_rope_layers=[1,1,1,0], 1=has-rope/0=NoPE).

This is DELIBERATELY NOT a resident-vs-CPU cosine floor, and used to be one — MEASURED (not
assumed) that this fixture cannot discriminate a correct NoPE implementation from a broken
one: with the real fix (zero invFreq on layer 3 only), with the fix reverted (real invFreq on
every layer, i.e. layer 3 wrongly ropes), and with EVERY layer's invFreq forced to zero (layers
0-2 wrongly skip rope too), the worst cosine against the CPU reference over 32 tokens was
0.9619, 0.9617, and 0.9624 respectively — a ~0.0006 spread, all three configurations equally
"passing" or "failing" any threshold that would separate them. The seeded/synthetic weights at
hidden=64 mean int8 quantization noise dominates the comparison regardless of rope correctness
— the SAME "cannot discriminate a real bug from quantization noise on unstructured weights"
finding this codebase already recorded for Mellum-on-Metal (features.go's FeatRopeMscale note).

The actual correctness gate is decoder.TestRopeInvFreqLayer_NoPEIsZero — a pure, backend-
agnostic unit test of RopeInvFreqLayer itself (exact zero/non-zero per layer, no GPU, no
quantization noise), plus the shipped rope2 kernel math being exact identity at invFreq==0 by
construction (backend/metal/kernels.go, backend/metal/rope_test.go's TestRope_mscale family already exercises
that kernel directly). This test's only job is: does declaring FeatNoPE actually let the model
go resident and run without error/NaN.
```

## TestPhiloxGumbelMSL_mutationDetectsAConstantChange

Moved from `backend/metal/gumbel_test.go` (the comment above `TestPhiloxGumbelMSL_mutationDetectsAConstantChange`) on 2026-10-09.

```text
TestPhiloxGumbelMSL_mutationDetectsAConstantChange applies R7b's own registered mutation check
(docs/measurements/sampled-gumbel-2026-09-20.md: "a Philox constant changed on the CUDA kernel →
mismatches with host-key gaps 1.4-5.2") to the MSL kernel: flip gumbel.go's philoxM0 constant
(0xD2511F53 -> 0xD2511F52), rebuild the library, and confirm TestGumbelDeviceAgreesWithHost's own
rule (every mismatch within 5e-5 of the host's own keys) goes red with LARGE gaps — proving the
gate can actually catch a broken kernel, not just pass vacuously on a correct one. Restores the
source afterward and confirms the restoration is byte-identical.
```

## TestSampledDecodeLadder_speed

Moved from `backend/metal/sampled_gumbel_speed_test.go` (the comment above `TestSampledDecodeLadder_speed`) on 2026-10-09.

```text
TestSampledDecodeLadder_speed is R7b Mac's speed measurement (docs/completed/red-october.md),
following the same protocol docs/measurements/sampled-gumbel-2026-09-20.md's CUDA/WebGPU numbers
used (paired against greedy, same session, interleaved with a rotating start, a discarded
warm-up round, and a do-nothing arm) — CUDA's own TestSampledDecodeLadder was not found
committed anywhere in this tree to port directly (checked: no match repo-wide), so this is a
from-scratch harness built to the SAME protocol description, not a line-for-line port.

THREE ARMS, one seed, one prompt, per round:
  - greedy       (Temperature: 0)
  - host draw    (Temperature: 1.0, GOINFER_NO_SAMPLE_FASTPATH=1) -- the do-nothing arm: proves
    the device path is worth having at all, not just that it beats itself
  - device draw  (Temperature: 1.0, fastpath default)

PAIRED, NOT POOLED (CLAUDE.md measurement discipline, rule 7): each round runs all three arms
back to back before the next round starts, and the ratio is computed PER ROUND, then those
per-round ratios are summarized (median + spread) -- never a ratio of pooled means, which would
carry between-round variance (thermal, scheduler noise) into the comparison.

DECODE-ONLY: timed from the first emitted token to the last (time-to-first-token subtracted),
not from the call start, so prefill cost (paid once, off this measurement's critical path in a
real decode-bound workload) doesn't dilute the per-token rate.

Run: GOINFER_HEAVY_TESTS=1 go test -tags goinfer_testhooks ./metal/ -run TestSampledDecodeLadder_speed -v -timeout 30m
```

### backend/metal/attention_prefill_fused_cachepad_test.go, on `const ctxCap = 37`

```text
const ctxCap = 37                                 // NOT a multiple of 8 — the exact shape C-01 describes
```

## Test files (metal-wM2): tracker labels and short history removed

Comment lines of the test files `backend/metal/resident_memguard_test.go`, `backend/metal/gumbel_test.go` and `backend/metal/moe_expert_major_prefill_test.go` that the diet cut down to what the test pins, verbatim, on 2026-10-10. The test names are unchanged; the larger stories are under their own `## Test...` headings above.


### backend/metal/resident_memguard_test.go, before `{"gptoss20b_on_16gb", 11280 * gb / 1000, 16 * uint64(gb), false},`

```text
THE MEASURED CASE. gpt-oss-20b's 11.28 GB of weights on a 16 GB MacBook drove swap to
35.98 GB of 36 GB and never completed or declined. It must be refused.
```


### backend/metal/resident_memguard_test.go, before `func TestMetalMemoryCeiling_takesTheStricterBound(t *testing.T) {`

```text
TestMetalMemoryCeiling_takesTheStricterBound is S4 item 3's own gate (task-never-swap-2026-09.md):
the combined ceiling must equal the static ram*residentMemFraction figure whenever the live
probe is unknown or looser, and must equal the LIVE figure whenever that is the tighter one —
never the other way around, since a live figure ALLOWED to widen the ceiling would reopen
exactly the darwin-UBC "guard that inverts under pressure" failure this file's own doc comment
on metalMemoryCeiling explains.
```


### backend/metal/resident_memguard_test.go, before `func TestResidentFitsMemory_honorsLiveCeiling(t *testing.T) {`

```text
TestResidentFitsMemory_honorsLiveCeiling is S4 item 3's own WIRING gate:
TestMetalMemoryCeiling_takesTheStricterBound above proves the combined-ceiling arithmetic in
isolation; this proves residentFitsMemory — the REAL load-time guard, not a private copy of the
same formula — actually reads through it. A version of residentFitsMemory that reverted to its
pre-item-3 static-only budget would still pass every other test in this file (they never touch
metalLiveAvailable) while silently ignoring a live probe reporting almost no memory at all —
exactly the wiring gap this guards against.
```


### backend/metal/resident_memguard_test.go, before `func TestMetalMoESlotsFromEnv(t *testing.T) {`

```text
TestMetalMoESlotsFromEnv is M-02's gate for the guard's half of the ordering fix:
residentFitsMemory must ask ResidentWeightBytesPaged for the SAME N that backend/metal/moe.go and
backend/metal/gemma4_moe.go are about to honor, not silently fall back to the unpaged number on
anything it cannot parse cleanly. Mirrors those two files' resolution exactly (metalMoESlotsRequest),
except an invalid/unset value means "assume unpaged" here (safe: buildResident still validates
and declines on a bad value) rather than a hard error.

Phase 2 (docs/completed/task-gpu-paths-2026-09.md — "Metal slots become an Option and a flag"): the
env-var cases below now go through a model whose Options.MoECacheSlots is 0 (unset), so
metalMoESlotsRequest's fallback to GOINFER_METAL_MOE_SLOTS is what's actually exercised — an
additional case pins the NEW priority order directly (Options wins over the env var when both
are set).
```


### backend/metal/resident_memguard_test.go, before `if hc0, hc1 := m.ResidentHostCopyBytes(0), m.ResidentHostCopyBytes(1); hc1 >= hc`

```text
The host-copy addend must ITSELF shrink under paging (that's the whole point of M-02's
distinction): paged experts stream, so ResidentHostCopyBytes(1) must be strictly smaller
than ResidentHostCopyBytes(0) whenever paging actually caps anything on this fixture.
```


### backend/metal/gumbel_test.go, before `func TestGumbelDeviceAgreesWithHost(t *testing.T) {`

```text
TestGumbelDeviceAgreesWithHost is the kernel gate for gumbel_stage1/2 (R7b Mac half), a direct
port of cuda's TestGumbelDeviceAgreesWithHost (backend/cuda/gumbel_test.go) — read its header first;
this uses the exact same pre-registered rule, rows and seeds.

PRE-REGISTERED RULE (written before the first run, matching the CUDA gate). The host draw
(decoder.gumbelDraw, f64 noise transform) is the reference; the device computes the same argmax
with an f32 transform. Philox is integer-exact, so the two agree except where the best two keys
are within a few f32 ulps. Therefore:

 1. Overall agreement >= 99.99% of draws (mismatch rate <= 1e-4).
 2. EVERY mismatch is a genuine near-tie: the HOST's own keys for the device's token and the
    host's token differ by <= 5e-5. A mismatch with a larger gap would mean the noise itself
    differs — a bug, not rounding.

Rows: the real vocab and sizes that are not multiples of 4 or of the block (GB_THREADS=256, so
the block is 1024 entries), normal / peaked / -inf-masked / flat; temperatures 0.3, 1.0, 2.0;
seeds and draw indices that exercise the high words of both.
```


### backend/metal/moe_expert_major_prefill_test.go, before `func TestMoEExpertMajor_ParityVsRowByRow(t *testing.T) {`

```text
TestMoEExpertMajor_ParityVsRowByRow verifies that the expert-major batched prefill
produces near-identical logits and matching argmax compared to the row-by-row fallback.
```

# Test files

Moved from the comments of the package's `_test.go` files (CC5); same conventions as above.

## TestWeightAlias_olderBundleTakesCopyPath

Moved from `backend/metal/alias_fixtures_test.go` (the comment above `TestWeightAlias_olderBundleTakesCopyPath`) on 2026-10-09.

```text
A bundle for a target other than Metal must still load with aliasing on: its 16-aligned singles alias, its fused groups
and the scales Metal cannot bind in place take the copy path, the logits stay bit-identical, and the banner says why and what
fixes it. A current metal-target file of the same model carries no such note, and the anonymous figure it reports is the small
remainder the format does not cover.

WHICH FORMAT THE "OLD" BUNDLE IS (F-D02, audit-metal-2026-09-30.md): this test used to call it a v12 file. It is built here by
today's prequant with GIWTargetNone, and the writer emits weights format v15 for every target, so it is a v15 NON-METAL bundle:
its int4 scales are stored as binary16 (v15) but not in the kind-7 / fused-group layout Metal binds, so they are converted into
a new buffer. The test now reads the version from each file's header and asserts it, so the label cannot go stale again.
```

## TestAliasForkProbe

Moved from `backend/metal/alias_forkprobe_test.go` (the comment above `TestAliasForkProbe`) on 2026-10-09.

```text
TestAliasForkProbe is the decisive experiment for the M26 alias collapse
(docs/measurements/s6-alias-2026-09-24.md, "The M26 alias arm collapses"): does a fork() of a process
that holds a GPU-wired no-copy buffer over a PROT_READ|MAP_PRIVATE file mapping copy the WHOLE mapping
eagerly? XNU says it must — IOPL wiring faults each page with write intent (COW copy into a wired shadow,
vm_pageout.c vm_object_iopl_request), marks the object true_share, and vm_map_fork then routes the entry
to slow_vm_map_fork_copy → vm_object_copy_slowly of the entire entry (vm_map.c, vm_object.c). The serving
swap guard forks every 2 s (exec of `sysctl`), so on a 15 GB mapping that copy is the collapse.

No model, no server. A fresh 2 GiB file of random bytes written with F_NOCACHE (uncached, so page-ins are
countable), mapped exactly as decoder.Load maps a .giw (aikit mmap.MapReadOnly), ONE no-copy buffer over
a 16 MiB page-aligned window mid-file, one dispatch touching one float per page of THAT WINDOW ONLY, and
fork+exec(/usr/bin/true) timed: before the mapping (t0), after the buffer exists but before any GPU touch
(t1), three times after the touch (t2a-c), and after the buffer is released and the file unmapped (t3).
An external shell samples vm_stat every 50 ms throughout, so a transient anonymous copy made during a
slow fork is seen even though the child frees it at exec.

Readings: t1 ≈ t0 and wired +≈1,024 pages at the touch, then t2 = seconds with system page-ins ≈ the
file's 131,072 pages and a transient Anonymous rise of the same size ⇒ H1 (window-precise wiring; fork
copies the whole entry) — the fix is a fork-free swap guard (and/or VM_INHERIT_NONE on the mapping).
wired +≈131,072 pages at the touch ⇒ H2 (the driver wires the whole region). t2 ≈ t0 ⇒ neither; the
M26 collapse needs another explanation. t3 ≈ t0 closes the loop: the wired buffer was the cause.
```

## TestAliasForkProbe.p2

Moved from `backend/metal/alias_forkprobe_test.go` (the comment at the P2 step) on 2026-10-09.

```text
P2: the GPU touches one float per page of the window only. NOTHING forks between the touch and the
first timed fork (vm_stat is itself a fork+exec — the first version of this probe called it right
after the touch and that untimed fork paged in the whole file; see the record).
```

## BenchmarkAttention

Moved from `backend/metal/attention_bench_test.go` (the comment above `BenchmarkAttention`) on 2026-10-09.

```text
BenchmarkAttention isolates decode's attention kernel (backend/metal/kernels.go, model.go: r.pAttn,
launch shape (nH*128, 128) one threadgroup per Q head) at a realistic long-context depth --
the V-read loop (`for(uint s=winStart;s<nKeys;s++) a += sc[s]*float(vb[s*kvDim+d])`) is the
per-token cost this isolates; qk-scoring/softmax are the same kernel but the V-read dominates
at depth (docs/legacy-benchmarks.md §B2: attention ~56% of a token at 2048 ctx).
```

## TestAttentionPrefillSteelMatchesFloat64

Moved from `backend/metal/attention_prefill_steel_test.go` (the comment above `TestAttentionPrefillSteelMatchesFloat64`) on 2026-10-09.

```text
TestAttentionPrefillSteelMatchesFloat64 (F-G01, docs/audit-metal-2026-09-30.md) runs attention_prefill_steel, the
prefill attention for every head-dim-128 model, against float64 attention over the same f16 Q, K and V. No test that
runs by default asserted anything about this kernel before; its evidence was one pooled fidelity run at startPos 0.
The cases cover what that run did not: startPos > 0 (every chunk after the first under chunked prefill, and every
prefix-reuse turn), M on both sides of the 32-row tile, a sliding window, three GQA groups, and peaked scores that
move the running max between key blocks. The launch, the fused-QKV row stride and the 8-row padding of Q and the
output are PrefillLast's; the K/V cache holds only the keys the call may read, rounded to 8 rows, not a context's
worth.
```

## TestAttentionPrefillSteelMatchesFloat64.maxAbs

Moved from `backend/metal/attention_prefill_steel_test.go` (the comment above `maxAbs`) on 2026-10-09.

```text
maxAbs is the audit's 0.05 (the fused kernel's bar) tightened to what this kernel measures: 4.1e-4 at worst, about
two f16 rounding steps of a unit-scale output (2026-10-01).
```

## TestLayerB_attentionParity

Moved from `backend/metal/attention_test.go` (the comment above `TestLayerB_attentionParity`) on 2026-10-09.

```text
TestLayerB_attentionParity — Layer B: the non-trivial kernel. GQA causal attention with
ONLINE (numerically-stable) softmax over the resident KV cache: for query head qh
(kv head kvh = qh/(nH/nKV)), score_s = scale·(q·k_s), streamed softmax over s∈[0,nKeys),
output = Σ softmax_s · v_s. One thread per query head (correct-first; the per-head
threadgroup parallelism is the tuning step). Validated vs a plain CPU softmax.
```

## r17Kernels

Moved from `backend/metal/attn_fa_blk_test.go` (the comment above `r17Kernels`) on 2026-10-09.

```text
r17Kernels is R17's step-2 prototype (docs/completed/red-october.md; docs/measurements/metal-decode-attn-r17-2026-09-25.md)
— attention_fa's first pass restructured in the shape of llama.cpp's flash_attn_ext_vec, as graded on 2026-09-25
(fidelity decision on set B, confirmation run 3.50x). It SHIPPED as attention_fa_blk in kernels.go (allKernels);
this is that shipped text rebuilt into the standalone library form the R17 harnesses compile (the prototype's own
macro name, its own #include), so the tests grade exactly what production dispatches.
TestAttnFABlkIsTheGradedKernel pins the rebuilt text to the SHA-256 of the source that was graded.
```

## r17GradedKernelSourceSHA256

Moved from `backend/metal/attn_fa_blk_test.go` (the comment above `r17GradedKernelSourceSHA256`) on 2026-10-09.

```text
r17GradedKernelSourceSHA256 is the SHA-256 of the prototype source graded 2026-09-25 (r17Kernels as committed in
39545bd6, the commit the pre-registered decision run was built from).
```

## TestAttnFABlkMatchesFloat64

Moved from `backend/metal/attn_fa_blk_test.go` (the comment above `TestAttnFABlkMatchesFloat64`) on 2026-10-09.

```text
TestAttnFABlkMatchesFloat64 checks the SHIPPED attention_fa_blk (both instantiations, at the production split
count) against float64 attention on synthetic inputs — no checkpoint. Key counts cover a chunk tail of one key
(1537), several rounds per simdgroup (3900, 4100), and the depth floor; inputs cover near-uniform and peaked
(sink-like) weights. The bound is a correctness bound, orders of magnitude above f32 rounding: a wrong key range,
scale, rescale or merge gives relative errors of 1e-3 and up. The kernel's measured error on real inputs is
~2e-7 median (metal-decode-attn-r17-2026-09-25.md).
```

## TestAttnFABlkSelection

Moved from `backend/metal/attn_fa_blk_test.go` (the comment above `TestAttnFABlkSelection`) on 2026-10-09.

```text
TestAttnFABlkSelection pins which kernel production dispatches as attention_fa's first pass. On the committed
llama-attnfa-tiny fixture (G=2) that is the block kernel exactly when attnFABlkAnyG is on, which it is since B-P02's
grade (2026-10-03); the G=2 instantiation sits outside the graded, hash-pinned region, and
TestAttnFABlk_anyGMatchesG7 is what pins it head for head against g7. With GOINFER_HEAVY_TESTS=1 and the checkpoints
in ~/models, attention_fa_blk for Qwen2.5-1.5B (G=6) and -7B (G=7) is checked by running the resident's own r.pAttnFA
on synthetic inputs and requiring output BIT-IDENTICAL to the graded kernel source (r17Kernels) compiled on its own.
```

## TestAttentionFA_positionSweep

Moved from `backend/metal/attn_fa_confound_test.go` (the comment above `TestAttentionFA_positionSweep`) on 2026-10-09.

```text
RESOLVED 2026-09-21 (docs/measurements/r2-attn-fa-rootcause-2026-09-21.md): both diagnostics
below measured something real and neither measured a kernel defect. The position linkage the
sweep found is the INPUT's — position 1602's forward pass has an element within ~1e-6 of an int8
activation-quantization rounding boundary, which attention_fa's sparse f32 reduction-order noise
crosses at layer 16 (r2_ctx_diff_test.go's accumulated-divergence table). The ULP control's
"immediate, uniform" divergence was evidence FOR that hypersensitivity, not against it: a scale
nudge is a dense perturbation of every score at every layer and crosses a boundary at once; the
proper control (shipped kernels + a 1e-6 residual nudge after layer 0, same magnitude as the
kernel's real discrepancy) reproduces attention_fa's 0.6-level logit jump at every step.

TestAttentionFA_positionSweep answers a sharp objection to the "call-count, not position"
conclusion in docs/measurements/r2-attn-fa-followup-2026-09-20.md: the two prefill depths
already tried, 1600 and 2200, are BOTH multiples of 8 — so "third decode call" and "key count ≡
3 (mod 4)" were the same event in both runs, and the earlier experiment cannot tell them apart.
attention_fa's own kernel groups work by 4 consecutive vocabulary-adjacent... no, by 4-key tiles
(its own doc comment: "cooperative load, 32 lanes x half4"), so a boundary condition tied to
nKeys mod 4 is a live, structurally-motivated alternative to "call count" that the prior
experiment could not rule out.

This sweeps prefillLen over 1601, 1602, 1603 — three depths NOT sharing 1600/2200's residue —
so the failing step's mod-4 alignment and its call-count alignment come apart. For each depth,
steps 0-4 land at positions (prefillLen+step); if the true trigger is "3rd decode call"
regardless of position, the first-divergent STEP stays at 2 for all three. If it is really
"nKeys ≡ 3 (mod 4)" (or any other position-linked residue), the first-divergent step moves
depth-to-depth (since prefillLen+step's residue mod 4 shifts as prefillLen shifts by 1).
```

## TestAttentionFA_ulpPerturbationControl

Moved from `backend/metal/attn_fa_confound_test.go` (the comment above `TestAttentionFA_ulpPerturbationControl`) on 2026-10-09.

```text
TestAttentionFA_ulpPerturbationControl tests the OTHER sharp alternative to "attention_fa has a
state-carrying bug": that "two clean decode steps, then a stable wrong plateau" is simply what
ANY non-bit-identical kernel eventually looks like once accumulated f32 error crosses a
downstream int8 activation-quantization rounding boundary — a discrete, not gradual, jump, by
construction of rounding. If that is right, deliberately perturbing the REFERENCE (shipped)
kernel's own attention scale by a single float32 ULP — nothing to do with attention_fa at all —
should reproduce the same qualitative signature: some early steps identical, then a stable
divergence once the rounding boundary is crossed.

Both arms here use the SAME (shipped) kernel; only r.uScale's bit pattern differs between them
by exactly one ULP. If this control shows the same "clean, then stable jump" shape, the shape
itself carries no information about a bug in attention_fa specifically — it would be expected
under R2's OWN registered fidelity gate (attention_fa is deliberately not bit-identical), and R2
can proceed to that gate directly rather than keep hunting for a mechanism. If the control stays
clean throughout (or diverges gradually, not in a sudden plateau), the signature IS diagnostic
and the search for a state-carrying mechanism in attention_fa specifically should continue.
```

## TestAttentionFA_endToEndReproductionDepth2200

Moved from `backend/metal/attn_fa_e2e_depth_test.go` (the comment above `TestAttentionFA_endToEndReproductionDepth2200`) on 2026-10-09.

```text
TestAttentionFA_endToEndReproductionDepth2200 is the depth-2200 twin of attn_fa_e2e_test.go's
keeper reproducer of the signature that PARKED R2 (docs/completed/red-october.md) on 2026-09-19.
EXPLAINED 2026-09-21 (docs/measurements/r2-attn-fa-rootcause-2026-09-21.md; instrument:
r2_ctx_diff_test.go): not a kernel defect — on identical inputs attention_fa matches the shipped
kernel to <=1e-5 at every layer and step; the logit divergence is one int8 activation-quantization
rounding crossing on accumulated f32 reduction-order noise (the kernel is non-bit-identical by
design), amplified downstream and carried forward by the KV cache. The numbers this test
measures are unchanged; what they mean is.

The reproduction is precise and fully deterministic (identical across repeated runs): batch-
prefill a real qwen2.5-1.5b checkpoint to depth 1600 (> attnFADepthFloor), then decode 5 tokens
one at a time, comparing logits against the SAME prefill+decode sequence with attention_fa
disabled. Steps 0-1 (pos 1600-1601) are BIT-PERFECT (cosine 1.0000000, maxAbs ~2.9e-6 — pure
f32 rounding noise, the same order of magnitude the isolated kernel gate shows). Step 2 onward
(pos >= 1602) jumps to a STABLE wrong result (cosine ~0.9995-0.9996, maxAbs ~0.57-0.62) and
stays there — not a growing numerical drift, not run-to-run noise (reproduced byte-for-byte
across independent test executions with fresh GPU state each time).

Ruled out (via GOINFER_ATTNFA_DEBUG=1's per-dispatch print at model.go's canUseAttnFA call
site): the dispatch parameters themselves (curNKeys, nSplit, G, hd) are correct and CONSTANT
across every layer and every decode step, exactly as this uniform-architecture model should
produce — so the divergence is not a parameter-computation bug. Also ruled out: cross-instance
GPU state (the shipped and attention_fa runs execute fully sequentially, one resident closed
before the next loads — see runOne's own teardown). Not yet investigated: whether Metal's
automatic hazard tracking correctly serializes the attention_fa -> attention_fa_combine buffer
dependency across the SPECIFIC pattern of repeated per-layer, per-token buffer reuse this
kernel pair uses (a genuine unknown, not a ruled-out hypothesis); whether something about the
SECOND-AND-LATER command buffer specifically (as opposed to the first) interacts badly with the
shared r.attnFAPartial/r.uAttnFAG/r.uAttnFANSplit scratch buffers this kernel reuses across
calls, unlike the shipped kernel's own per-call-safe buffer usage.
```

## TestAttentionFA_endToEndReproduction

Moved from `backend/metal/attn_fa_e2e_test.go` (the comment above `TestAttentionFA_endToEndReproduction`) on 2026-10-09.

```text
TestAttentionFA_endToEndReproduction is the KEEPER reproducer of the end-to-end signature that
PARKED R2 (docs/completed/red-october.md) on 2026-09-19: a kernel proven correct in isolation (16/16
adversarial cases in TestAttentionFA_vsReference, cosine 1.0000000 every time) whose logits
diverge from the shipped kernel's from decode step 2 on. EXPLAINED 2026-09-21
(docs/measurements/r2-attn-fa-rootcause-2026-09-21.md; instrument: r2_ctx_diff_test.go): not a
kernel defect. On identical inputs attention_fa matches the shipped kernel to <=1e-5 at every
layer and step; the divergence is ONE int8 activation-quantization rounding crossing at layer 16
of position 1602, on accumulated f32 reduction-order noise (the kernel is non-bit-identical by
design), amplified by the layers after it and carried forward by the KV cache — a shipped-kernel
run with a 1e-6 residual nudge reproduces the same 0.6-level jump. The numbers below are still
exactly what this harness measures; what changed is what they mean. R1's same-day layer-26
investigation, filed beside this one, was likewise an instrument error (a coarser arm used as
ground truth; r1-layer26-rootcause-2026-09-20.md) — a different mechanism, same lesson.

The reproduction is precise and fully deterministic (identical across repeated runs): batch-
prefill a real qwen2.5-1.5b checkpoint to depth 1600 (> attnFADepthFloor), then decode 5 tokens
one at a time, comparing logits against the SAME prefill+decode sequence with attention_fa
disabled. Steps 0-1 (pos 1600-1601) are BIT-PERFECT (cosine 1.0000000, maxAbs ~2.9e-6 — pure
f32 rounding noise, the same order of magnitude the isolated kernel gate shows). Step 2 onward
(pos >= 1602) jumps to a STABLE wrong result (cosine ~0.9995-0.9996, maxAbs ~0.57-0.62) and
stays there — not a growing numerical drift, not run-to-run noise (reproduced byte-for-byte
across independent test executions with fresh GPU state each time).

Ruled out (via GOINFER_ATTNFA_DEBUG=1's per-dispatch print at model.go's canUseAttnFA call
site): the dispatch parameters themselves (curNKeys, nSplit, G, hd) are correct and CONSTANT
across every layer and every decode step, exactly as this uniform-architecture model should
produce — so the divergence is not a parameter-computation bug. Also ruled out: cross-instance
GPU state (the shipped and attention_fa runs execute fully sequentially, one resident closed
before the next loads — see runOne's own teardown). Not yet investigated: whether Metal's
automatic hazard tracking correctly serializes the attention_fa -> attention_fa_combine buffer
dependency across the SPECIFIC pattern of repeated per-layer, per-token buffer reuse this
kernel pair uses (a genuine unknown, not a ruled-out hypothesis); whether something about the
SECOND-AND-LATER command buffer specifically (as opposed to the first) interacts badly with the
shared r.attnFAPartial/r.uAttnFAG/r.uAttnFANSplit scratch buffers this kernel reuses across
calls, unlike the shipped kernel's own per-call-safe buffer usage.
```

## TestAttentionFA_pipelinedEncodeRace

Moved from `backend/metal/attn_fa_pipeline_race_test.go` (the comment above `TestAttentionFA_pipelinedEncodeRace`) on 2026-10-09.

```text
TestAttentionFA_pipelinedEncodeRace is R2's own suggested next step
(r2-attn-fa-2026-09-19.md): a minimal, isolated repro chaining several
command buffers under the REAL production pipelining pattern (encode
buffer N+1 while buffer N is still executing — backend/metal/model.go's execLoop,
Commit()/FinishEncoding()/WaitDone(), NOT the synchronous Begin()/End()
attn_fa_test.go's gate (1) uses) instead of a full 28-layer real model.

Production's shared uniform buffers (r.uAttnFAG/r.uAttnFANSplit) are
SetU32'd — a raw CPU write to shared memory, not a tracked Metal command —
while encoding buffer N+1, which happens WHILE buffer N is still
executing on the GPU. In production this is harmless because G/nSplit
never change between layers or decode steps (the debug print already
proved this). This test uses the SAME shared-buffer-SetU32-during-encode
pattern but varies the value every iteration specifically so a real race
becomes OBSERVABLE — if buffer N's dispatch reads iteration N+1's value
instead of its own, that is the mechanism, confirmed in isolation rather
than inferred from a 28-layer model's stably-wrong logits.
```

## TestAttentionFA_vsReference

Moved from `backend/metal/attn_fa_test.go` (the comment above `TestAttentionFA_vsReference`) on 2026-10-09.

```text
TestAttentionFA_vsReference is R2's (docs/completed/red-october.md) gate (1), basic form: the new
attention_fa/attention_fa_combine pair against the CPU f64-shaped reference (cpuAttention,
shared with TestAttention_ShippedKernelShapes), at the "control qwen2.5-1.5b" shape (hd=128,
the only head width this kernel supports — see its own doc comment) and a handful of nKeys/nSplit
combinations. Not yet the amended runAttnCase-pattern cases (hot key at split boundaries, a
rising-score ramp) — this is the first correctness pass, proving the mechanism before the harder
adversarial inputs.
```

## TestZZ_attnKVWidthProbe

Moved from `backend/metal/attn_kvwidth_probe_test.go` (the comment above `TestZZ_attnKVWidthProbe`) on 2026-10-09.

```text
TestZZ_attnKVWidthProbe — the P4 deciding measurement. Re-runs the
2026-08-04 collapse probe with a THIRD arm: half the DRAM bytes per key at the SAME element count
(int8 KV vs the f16 baseline — q8's exact byte profile), to separate BANDWIDTH from LATENCY.

The original probe pinned every K/V read to key 0 (zero distinct DRAM) and saw all-28-layer
attention 21.5→5.3 ms — 75% of attention is distinct per-key reads. But pinning collapses BOTH
bytes AND latency (key 0 stays cached), so it cannot say whether q8 (fewer bytes, same number of
serial reads) helps. This probe adds `attn_q8`: hd elements per key at 1 byte each instead of 2,
same loop / same ALU / same threadgroups, half the DRAM bytes.

  - if q8 time drops ~proportionally toward the full baseline → BANDWIDTH-bound → P4 BUILDS (q8 is a
    Metal speed lever, CUDA a reachability one).
  - if q8 barely moves off full → the reads are latency-exposed, bytes aren't the bind → P4 is
    CUDA-reachability-only (q8 for VRAM, not Metal speed).

`attn_pin0` is the harness self-check: it must reproduce the known collapse (~4× off full), or the
microbench geometry is wrong and the q8 number is not to be trusted. Opt-in; a timing diagnostic,
not a gate.
```

## TestZZ_attnKVWidthProbe.selfcheck

Moved from `backend/metal/attn_kvwidth_probe_test.go` (the comment at the pin0 self-check) on 2026-10-09.

```text
Harness self-check: pin0 must collapse (~4× off full), matching the 2026-08-04 21.5→5.3 ms.
```

## TestZZ_attnM3ThreadWidth

Moved from `backend/metal/attn_m3_probe_test.go` (the comment above `TestZZ_attnM3ThreadWidth`) on 2026-10-09.

```text
TestZZ_attnM3ThreadWidth — plan §M3 first data point: the Metal FA go/no-go. On M=1 decode the
FA "don't materialize the score vector" benefit does NOT apply (the score vector is only nKeys
floats), so the only lever an FA-style rewrite has over the shipped one-threadgroup-per-head serial
pass is MORE IN-FLIGHT PARALLELISM to hide the DRAM-latency wall the half-width probe found (q8
moved attention only 12% → latency-bound, not byte-bound). This sweeps the per-head threadgroup
WIDTH (128 = shipped → 256 → 512): more threads = fewer keys/thread = more concurrent K/V loads in
flight per head. If a wider tile materially beats 128, an occupancy/latency lever exists and M3 is
a GO; if it is flat, the latency wall holds regardless of parallelism and the honest M3 outcome is
a refutation joining the A2-Metal record ("the lever is elsewhere, or accept the floor").

This is not the FA kernel — it is the go/no-go probe that says whether building one could help.
Opt-in timing diagnostic, not a gate.
```

## TestAttention_ShippedKernelShapes

Moved from `backend/metal/attn_shape_test.go` (the comment above `TestAttention_ShippedKernelShapes`) on 2026-10-09.

```text
TestAttention_ShippedKernelShapes drives the SHIPPED attention kernel (allKernels, the one
model.go dispatches) at Gemma 3's exact attention shape and at the control's, on REALISTIC
attention patterns — the case the existing coverage structurally cannot reach.

Why this gap exists. Metal's gemma3 parity carries a Gemma-only residual of -0.104 against its
own CPU-int4 twin (backend/metal/quantbar_test.go) that the weights do not explain (the double
quantization measured free — decoder/requant_test.go), so a Gemma-specific kernel is wrong. The
shape of the residual points here: 9 gaps >3% with a worst near-tie of 40.8% is not what a
per-layer precision delta compounding over 34 layers looks like (that is a smooth droop) — it
is an op failing on PARTICULAR positions. And multi-key attention at hd=256 is the one op that
is both Gemma-specific and untested:

  - the dense control is hd=128, so it is blind to an hd=256 fault by construction;
  - attention_test.go compiles its own INLINE copy of the kernel, not the shipped source;
  - layer_test.go runs the shipped one, but at hd=64 — and does not bind `window` at all;
  - the position-0 analysis could never see it: at pos 0 attention output IS v0 exactly, so
    multi-key softmax never runs. Every Gemma number that mattered lives at pos>0.

The patterns matter as much as the shape. Random q/k give a DIFFUSE softmax where every key
contributes ~1/nKeys and errors average out — which is why a random-weight synthetic passed at
0.997 while the real model does not. Real attention is SHARP (one key dominant) and real V
carries outliers, so this drives both: sharp scores, an outlier V row, and Gemma's own
near-zero-norm sink at key 0.
```

## TestAttention_ShippedKernelShapes.gemma4

Moved from `backend/metal/attn_shape_test.go` (the comment at the gemma4 global rows) on 2026-10-09.

```text
Gemma 4's global layers run at hd=512 (g4.GlobalHeadDim), and NOTHING on Metal has ever
driven the attention kernel there — this is 9c's single biggest kernel unknown, retired
here before the port. The kernel decomposes each head over a fixed 128-thread block, so
hd=512 = 4 elems/thread stresses the wide end the same way CUDA's hd 128/256/512 sweep did
(933201c, cosine ≈ 1.0). The first row is the pure single-variable mutation off the green
gemma3-4b global row above (only hd 256→512 changes), so a red is attributable to head
width, not the contract. The next two are Gemma 4's REAL global geometry (nKV=2, K=V, no
window) at short and long ctx — the shape 9c will actually dispatch.
```

## TestAttention_ShippedKernelShapes.norm

Moved from `backend/metal/attn_shape_test.go` (the comment at the norm log line) on 2026-10-09.

```text
Norm is reported next to cosine deliberately: the sink hunt burned a week on a
cosine that was meaningless because the vector under it was near-zero. Never again
read one without the other.
```

## TestAuditAP02_shortPromptTiming

Moved from `backend/metal/audit_ap02_test.go` (the comment above `TestAuditAP02_shortPromptTiming`) on 2026-10-09.

```text
pre-registration"): a fresh K-token prompt's wall time three ways, as T1.10 timed it, but on the build A-P01 changed
(its smaller tiles made the C <= 32 pass 1.8x faster, so T1.10's step / pass figures no longer describe the pass):
```

## TestAuditM26_pagedProbe.scalecache

Moved from `backend/metal/audit_m26_test.go` (the comment above the build heartbeat) on 2026-10-09.

```text
C-P01 (2026-10-02): the pager stages scales from the mapping, so there is no scale cache to size. The old
binary's figure (experts × per-expert scale words × 2 bytes) was 1361.2 MB; the heap line at token 32 is the
measurement now.
```

## TestGemmaBisect_PerLayer

Moved from `backend/metal/bisect_test.go` (the comment above `TestGemmaBisect_PerLayer`) on 2026-10-09.

```text
TestGemmaBisect_PerLayer walks the residual stream layer by layer, Metal vs CPU, to locate
WHERE Metal's Gemma-only parity residual enters.

What is already known, so this test does not re-litigate it:
  - int4 costs gemma3 0.99→0.92 of logit cosine and the control ~nothing (quantbar_test.go).
    That part is the quantization class at gemma's shape and is not a bug.
  - Metal still adds a further -0.104 on gemma and NOTHING on the control. That part is a bug.
  - It is not the weights: the double quantization measured free (decoder/requant_test.go).
  - It is not multi-key attention at hd=256: the shipped kernel is exact there, including
    sharp softmax, outlier V, sink, and window engaged (attn_shape_test.go).

So a Gemma-specific op in the compute path is wrong, and the residual's SHAPE says which kind:
9 gaps >3% with a worst near-tie of 40.8% is not a per-layer precision delta compounding over
34 layers (that would be a smooth droop). It is an op failing on particular positions.

Three deliberate choices, each one a lesson already paid for:

 1. Reference is CPU-INT4, not CPU-int8. Metal's weights are now measured equivalent to the
    decoder's int4, so int4 is the like-for-like reference; int8 would fold the (large, real,
    not-a-bug) quantization cost into every number and hide the -0.104 underneath it.
 2. NORM is reported beside cosine at every layer. The sink cost a week because a cosine was
    read off a near-zero vector. A collapsing norm and a collapsing cosine are different bugs.
 3. The probe is an ORDINARY token at pos>0. At pos 0 attention output is v0 exactly and RoPE
    is the identity — the two ops most under suspicion do not even run, which is precisely why
    the earlier pos-0 analysis saw nothing.

Each layer is tagged local/global (gemma's 5:1). If the jump tracks the global layers, the
carrier is attention/window/per-layer-RoPE; if it is uniform, it is a per-layer op.
```

## TestGemmaBisect_PerLayer.reconcile

Moved from `backend/metal/bisect_test.go` (the comment at the cross-backend reconciliation) on 2026-10-09.

```text
Cross-backend reconciliation with the CUDA box. Three references at each target channel +
neighbors, at the pre-final-norm tap (pos 5):
  metal      — Metal resident (int4 weight × int8 activation, W4A8)
  cpu-int4   — decoder Quant:int4 == MatmulBTW4A8, ALSO int8 activation → shares the crush
  cpu-int8w  — decoder Quant:int8 (weight-only) == MatmulBTQ8, int8 weight × f32 ACTIVATION
               → NO activation crush, so its SIGN is the ground truth on crushed channels.
The crux the CUDA box surfaced: our two "int4" references disagreed because BOTH quantize
activations to int8 and round the near-zero crushed channels differently. cpu-int8w removes
the activation quant, so whichever of metal/cpu-int4 disagrees with cpu-int8w's SIGN is the
one that flipped. (Off-by-one is ruled out: the 443 spike sits at index 443 on both boxes.)
```

## TestGemmaBisect_Head

Moved from `backend/metal/bisect_test.go` (the comment above `TestGemmaBisect_Head`) on 2026-10-09.

```text
TestGemmaBisect_Head splits the ONE step the per-layer bisect leaves whole: final-norm → LM
head. The per-layer walk showed gemma's trunk lands at cosine ~0.981 (control ~0.993) yet the
logits collapse to 0.818 (control 0.990) — so almost the entire Gemma-only residual enters
HERE, not in the 34 layers. This test says which of the two sub-steps:
```

## TestGemmaTraceDims

Moved from `backend/metal/bisect_test.go` (the comment above `TestGemmaTraceDims`) on 2026-10-09.

```text
TestGemmaTraceDims follows Gemma's massive-activation dims down the layer stack to find WHERE
Metal clobbers them. The head bisect showed the final-norm amplifies a handful of outlier dims
(1698/1730/2482/1723/227) that Metal has zeroed or sign-flipped; an all-dims cosine can't see 6
bad channels in 2560, so this prints those channels explicitly at every layer, Metal vs CPU.
```

## TestBytesToU32_matchesManualLE

Moved from `backend/metal/bytestou32_test.go` (the comment above `TestBytesToU32_matchesManualLE`) on 2026-10-09.

```text
TestBytesToU32_matchesManualLE gates N-29 (audit-metal-2026-09-12.md): bytesToU32 used to
reconstruct each word with a per-byte shift-and-mask loop; it now does one bulk copy into a
freshly-allocated (always 4-aligned) []uint32's own byte view. Confirmed red without the fix by
temporarily reverting to a deliberately wrong byte order (big-endian) — this test caught it
immediately, since the oracle below is independently computed via encoding/binary rather than by
re-deriving the same shift expression bytesToU32 itself uses.
```

## TestCB01ChainAB.warm

Moved from `backend/metal/cb01_grade_test.go` (the comment at the discarded cold generation) on 2026-10-09.

```text
The first Generate prefills the prompt cold; every later one reuses 63 of its 64 tokens and re-forwards the last on
the decode path, whose logits differ by ulps (int8 activations against the pass's f16; the E-P01 entry of the task
doc's log). Greedy's argmax survives that; a near-tie Gumbel draw need not (measured on the 0.5B at T=1: two
chain-off arms, cold then warm, part at token 18). So one cold generation is discarded, and every compared arm is warm.
```

## TestMetal_CloseFreesMemory

Moved from `backend/metal/close_leak_test.go` (the comment above `TestMetal_CloseFreesMemory`) on 2026-10-09.

```text
Why this matters: purego has no ARC and Metal has no context-destroy to reclaim in bulk, so
every MTLBuffer must be released explicitly. Close() used to free NOTHING — it closed the
executor channel and returned, on the documented assumption of a "single-model lifetime".
cmd/serve is multi-model with /admin/models/unload, so that assumption leaked a whole model
(weights + per-layer KV + MoE experts) per load. Invisible in a one-model run — which is
exactly why it survived.
```

## TestMetal_CloseFreesMemory.device

Moved from `backend/metal/close_leak_test.go` (the comment at the device-reported gate) on 2026-10-09.

```text
The device-reported gate (C-G01, docs/audit-metal-2026-09-30.md): on UMA a leaked MTLBuffer need not show in RSS
(macOS compresses idle pages out), so RSS alone can pass a real leak. MTLDevice's own total counts every buffer
still allocated on the GPU, whichever Device handle made it. Measured 2026-10-01: back to the same byte count after
every cycle. The slack is far below one resident's buffers.
```

## TestMetal_CloseFreesMemory.cycle

Moved from `backend/metal/close_leak_test.go` (the comment at the growth bound) on 2026-10-09.

```text
Each cycle allocates ~0.4 GB of Metal buffers (int8 weights re-quantized to int4 + KV; 401 MB by
CurrentAllocatedSize, 2026-10-01). If Close frees, growth across 4 cycles stays near zero; if it leaks, it is GBs.
```

## TestMetal_PrefillScratchDoesNotLeak

Moved from `backend/metal/close_leak_test.go` (the comment above `TestMetal_PrefillScratchDoesNotLeak`) on 2026-10-09.

```text
TestMetal_PrefillScratchDoesNotLeak is the C5 gate: PrefillLast used to allocate ~24 per-call
scratch/uniform buffers onto the device ledger and free NONE until Close, so every request
leaked ~100–150 MB (7B) of unified memory — a ratchet, since cmd/serve calls PrefillLast once
per request. The mustBuf OOM panic that eventually followed is recovered only on BuildResident's
path, not prefill's, so it killed serve. The existing close_leak tests pin load/Forward/Close
cycles, not per-REQUEST prefill growth — which is why this class was invisible.

Signal (same as the sibling gates): run many PrefillLast calls against ONE resident model and
watch the trajectory. Per-call release → flat; the old leak → a staircase of ~24 buffers/call.
```

## TestMetal_CloseWithSecondModelAlive

Moved from `backend/metal/close_leak_test.go` (the comment above `TestMetal_CloseWithSecondModelAlive`) on 2026-10-09.

```text
TestMetal_CloseWithSecondModelAlive is the condition the Linux box warned about: their first
CUDA fix looked correct under a single load/close cycle and was NOT — the bug only showed with
a second context/model alive. Two hazards it covers that a sequential test cannot:
```

## TestMetal_CloseWithSecondModelAlive.rss

Moved from `backend/metal/close_leak_test.go` (the comment at the ledger assertion) on 2026-10-09.

```text
RSS cannot answer this on a loaded machine: an earlier version loaded a C after closing A and
checked RSS stayed flat, but macOS returns freed MTLBuffer pages to the allocator (not the OS)
and COMPRESSES inactive pages under memory pressure — so the reuse probe read a clean free as a
leak when the box was busy (swinging +2 MB idle to +560 MB loaded on identical, correct code),
and, worse, a real leak (ReleaseAll neutered) DID NOT ratchet RSS because the leaked pages were
compressed straight back out. RSS is unreliable in both directions here.
```

## TestMetalResident_C11_argmaxEqualsFullLogits

Moved from `backend/metal/cmdbuf_status_test.go` (the comment above `TestMetalResident_C11_argmaxEqualsFullLogits`) on 2026-10-09.

```text

N-33: this used to say "C-10's buildResident guard declines any non-%8 vocab to the CPU". It
does not, and model.go says so explicitly — vocab is NOT checked there, because the LM head is
pinned int8 and dispatches gemv_w8a8_coal (no hazard) or gemv_w8a8_amax, and ForwardArgmax
ROUTES a non-%8 vocab around the hazardous kernel (full logits + host argmax) rather than
declining the family. The code is right; this comment described a guard that was considered
and not built.
```

## TestCohereResidentSmokeMetal.pairwise

Moved from `backend/metal/cohere_resident_smoke_test.go` (the comment at the pairwise-RoPE decline) on 2026-10-09.

```text
CORRECTION 2026-10-01 (written on the CUDA box, NOT run on a Mac): Cohere/Cohere2 rotate
GPT-J PAIRWISE (dims 2d, 2d+1) and Metal's `rope` kernel is NeoX half-split, so
FeatPairwiseRoPE is declared by CUDA only and Metal now DECLINES these families to the CPU path.
This smoke test could not see why that matters: it checks admission + no NaN, and a wrong
rotation is exact at position 0 and fluent-looking after (the CUDA resident ran real
Command-R7B / Aya wrong that way, worst per-position cosine -0.075 / -0.041). Until Metal has
pairwise rope kernels, a decline naming the feature is the PASS; when it declares the
feature this test falls through to the original admission + no-NaN smoke below, and the
session that ports the kernels must add a peaked-attention resident-vs-CPU gate beside it
(backend/cuda/pairwise_rope_resident_parity_test.go is the template).
```

## TestCopyBytesToU32Buf_oversizedSrcPanics

Moved from `backend/metal/copybytes_bounds_test.go` (the comment above `TestCopyBytesToU32Buf_oversizedSrcPanics`) on 2026-10-09.

```text
TestCopyBytesToU32Buf_oversizedSrcPanics gates N-33 (audit-metal-2026-09-12.md):
copyBytesToU32Buf used to unsafe.Slice-reinterpret dst and Go-copy src into it, which silently
truncates an oversized src with no error — the exact gap gpu.Upload's own bounds check exists to
close. Confirmed red without the fix: the old implementation returned normally on an oversized
src (truncating it into dst) instead of panicking.
```

## TestDB01_prefillFromZeroResetsState

Moved from `backend/metal/db01_prefill_test.go` (the comment above `TestDB01_prefillFromZeroResetsState`) on 2026-10-09.

```text
TestDB01_prefillFromZeroResetsState (D-B01): PrefillLast from position 0 is a fresh sequence, so a hybrid's DeltaNet
window and state start from zero, as Forward(pos 0) makes them. The pass continues whatever state the resident holds
(right for a continuation), so without the reset a new prompt prefilled after another one started from the previous
sequence's state: the fidelity gate's pass arm did, after its sequential arm, and read 115 hard flips to the
sequential arm's 15 on a K = 8 smoke. Through metalResident.PrefillLast, the entry point the decoder and the gate
call: prompt B after prompt A must equal prompt B on a reset resident, logits and state bit for bit.
```

## TestEnsurePrefill_latchesFailure

Moved from `backend/metal/ensureprefill_latch_test.go` (the comment above `TestEnsurePrefill_latchesFailure`) on 2026-10-09.

```text
TestEnsurePrefill_latchesFailure gates N-47 (audit-2026-09-10.md): a failed ensurePrefill used
to leave r.pf == nil with no record of WHY, so every later PrefillLast call re-ran the full MSL
compile from scratch just to panic identically again. Confirmed red without the fix: with the
pfErr short-circuit removed, ensurePrefill fell through to the real compile attempt against this
test's zero-value (no real Metal setup) Device and panicked with an unrelated compile-landmine
message instead of the cached sentinel — proving the short-circuit, not the compile itself, is
what this test pins.

The fast path this test exercises (r.pfErr already set) runs entirely before ensurePrefill
touches r.d, so a bare &resident{} with no real Device proves the short-circuit never reaches
the expensive compile path — no Metal device needed for this half of the fix.
```

## TestDeltaNetKernels_mutations.collapse

Moved from `backend/metal/deltanet_test.go` (the comment at the collapse-the-state-row case) on 2026-10-09.

```text
A first attempt swapped hv/hk in the offset formula, but at this test's REAL geometry
hk==hv==128 makes that a no-op (numerically identical). A second attempt permuted
(headV,vd)->row bijectively — also invisible: a thread's row is never read by any
OTHER thread, so consistently relocating one thread's own private storage changes
nothing about what it computes, only where. The actual bug class "un-transposing"
guards against is state ADDRESSES COLLIDING across threads, which a bijection can't
produce by construction. This drops the vd term instead, so every value head sharing
one key head... no, every vd for a fixed headV now aliases ONE row: max offset
(nv-1)*hk = 47*128 = 6016, safely in-bounds, and the per-thread exclusivity the file
header calls out ("no cross-thread sharing") is exactly what breaks.
```

## TestExecutorAttnPlan

Moved from `backend/metal/exec_plan_test.go` (the comment above `TestExecutorAttnPlan`) on 2026-10-09.

```text
TestExecutorAttnPlan pins the pipelined executor's attention plan to each job's OWN key count.

execLoop encodes token t+1's command buffer while token t runs on the GPU. What that encode bakes in
includes the attention plan: whether a layer dispatches attention_fa (canUseAttnFA's depth gate at
attnFADepthFloor) and attention_fa's split grid (attnFASplitFor). Those decisions used to read the
resident's key count at encode time — the PREVIOUS job's — so (found 2026-09-25, R17:
docs/measurements/metal-decode-attn-r17-2026-09-25.md):
  - in steady decode the plan lagged one token (the first step at 1536 keys ran the shipped kernel);
  - the first decode step of a new request ran the plan of wherever the previous request stopped —
    attention_fa below its floor after a long request, with a grid sized for the old depth and a split
    uniform sized for the new one; the shipped kernel after a short request;
  - after ForwardBatch (which zeroes the depth reading) the next step declined attention_fa at any depth.

The oracle is the synchronous path (ForwardEmb / PrefillLast), which always sets the position before it
encodes. Every sequence below runs through the production adapter (metalResident.Forward -> the executor)
and must be BIT-IDENTICAL to the same sequence run synchronously, with nothing flushed in between — the
executor's state carries over across "requests" exactly as it does in a server.

Fixture: testdata/llama-attnfa-tiny (dense GQA, head dim 128 — the one committed fixture attention_fa
engages on; see snapshot_golden_test.go). A few seconds; no heavy assets.
```

## mc3MMAKernels

Moved from `backend/metal/gemm_mma8_mc3_test.go` (the comment above `mc3MMAKernels`) on 2026-10-09.

```text
mc3MMAKernels is MC3's matrix-unit prototype (docs/tasks/parked/task-concurrency-2026-09.md), TEST-ONLY: a W4A8 GEMM for
up to 8 decode sequences on simdgroup_matrix, sized for decode rather than prefill. The prefill GEMM's 64-token tile
costs the same at M = 1 as at M = 64 (TestMC3S0PrefillGEMMSmallM: 12-14x one decode GEMV), so this one's token tile
is a single 8x8 fragment column: C^T[feature][token] = W[feature][k] . A^T[k][token].
```

## TestGemma4_26B_autoPagedRuns

Moved from `backend/metal/gemma4_26b_autopaged_test.go` (the comment above `TestGemma4_26B_autoPagedRuns`) on 2026-10-09.

```text
TestGemma4_26B_autoPagedRuns is R11(c) (docs/completed/red-october.md): the M26 row re-run against
the AUTO-SIZED pager (decoder.Options.MoECacheExperts with MoECacheSlots left at 0), not a
hand-picked N the way TestGemma4_26B_pagedRuns (GOINFER_METAL_MOE_SLOTS, N=32 default) exercises.
metalMoESlotsRequest (backend/metal/backend.go) only calls the real autoMoESlots formula when
MoECacheExperts is set and no explicit slot count is given — GOINFER_METAL_MOE_SLOTS bypasses
that path entirely, so the existing test does not answer this brief's question.

SAFETY (the reason this is its own test, run in isolation, not folded into a sweep): this exact
model class (M26, alongside M35/H27) produced a real kernel panic on this machine via the
CPU-staged fallback (benchmarks.md "M35/M26 on the Mac"). MoECacheExperts's paged path is a
DIFFERENT, GPU-resident mechanism (contiguous per-layer expert-slot pool, on-demand pread) that
measured a real, if slow, decode rate in that same record (~2 tok/s) — not the disaster path —
but only when it actually engages, which is why r.g4moe.paged and the auto-sized N are asserted
BEFORE any decode step runs, not inferred from the outcome. Bounded to 4 timed decode steps
(mirrors TestGemma4_26B_pagedRuns's own 5-token bound), RSS logged before/after load and after
every step so a runaway is visible immediately rather than discovered after the fact.

MEASURED, 2026-09-20 (docs/measurements/metal-moe-autopager-m26-2026-09-20.md): this test's own
in-process safeguards (DecodePath/g4moe.paged checks, the RSS kill switch) correctly confirmed
the right mechanism engages, but did NOT prevent a real near-incident — an externally-monitored
run showed system swap spiral to 12+ GB within ~50s of process start, entirely during
decoder.Load/buildResident, well before this test's own RSS check (which reads low because the
spike is transient host-side mmap/parse traffic that settles before buildResident returns) had
anything to catch. Killed manually from outside the test process. A SEPARATE, EXTERNAL memory
monitor is not optional context when running this test — see the record for what one looks
like and why the in-process guards alone were not enough here.
```

## TestGemma4_26B_pagedRuns.informational

Moved from `backend/metal/gemma4_26b_paged_test.go` (the comment at the INFORMATIONAL argmax log) on 2026-10-09.

```text
absolute character — that was a 2-layer tiny-fixture number, the WRONG bar (box finding f93bda1:
"conditioning ≠ geometry"). The geometry-composition GATE is the calibrated int4 envelope on the
scaled-dense fixture (TestGemma4DenseScaled_metalParity: pos-0 0.982, mean within envelope,
```

## TestGemma4DenseScaled_metalParity

Moved from `backend/metal/gemma4_dense_scaled_test.go` (the comment above `TestGemma4DenseScaled_metalParity`) on 2026-10-09.

```text
TestGemma4DenseScaled_metalParity is the Metal mirror of the box's CUDA scaled-dense gate
(backend/cuda/gemma4_dense_scaled_test.go, f93bda1) — the DEPTH/REAL-GEOMETRY control the 26B needed and
the tiny fixtures lacked. Scaled dense Gemma 4: hidden 1024, 12 layers, 5:1 sliding/full, REAL head
dims 256 local / 512 global, K=V globals, sandwich, softcap 30 — fits non-paged (~55 MB int4).

It settles whether the 26B secondary-gate divergence is a Metal composition BUG or int4 CONDITIONING
at depth. The box found "conditioning ≠ geometry": goinfer's CPU forward is bit-right at this
geometry (cosine 1.0 vs HF golden), and CUDA composes within the int4 envelope. The gate is the
CALIBRATED envelope, not an absolute floor: Metal must agree with CPU-int4 at least as well ON
AVERAGE as int4 agrees with f32 (holds by construction — activation perturbation < weight
perturbation — unless a real kernel bug diverges faster than the fixture's own quantization).
If Metal passes here at hd=256/512, the 26B "divergence" is int4 conditioning at 64-layer depth
(worse with more layers + a specific prompt), NOT a Metal attention bug.
```

## TestGemma4DenseScaled_metalParity.pos0

Moved from `backend/metal/gemma4_dense_scaled_test.go` (the comment at the pos-0 floor) on 2026-10-09.

```text
pos-0 kernel correctness (no KV accumulation): the 256-local/512-global geometry must compose.
(S1.0 amendment, docs/completed/task-multimodal-support-2026-10.md: raised from 0.97 after the dense layer scalar and v_norm fixes, between the before-fix 0.982297 and after-fix 0.999148 readings)
```

## TestGemma4DenseScaled_metalParity.meanfloor

Moved from `backend/metal/gemma4_dense_scaled_test.go` (the comment at the mean floor) on 2026-10-09.

```text
S1.0 amendment (docs/completed/task-multimodal-support-2026-10.md): a floor on the mean itself, between the
before-fix 0.858647 and after-fix 0.926917 readings of the dense layer scalar and v_norm fixes.
```

## TestGemma4_depthSweep

Moved from `backend/metal/gemma4_depth_sweep_test.go` (the comment above `TestGemma4_depthSweep`) on 2026-10-09.

```text
TestGemma4_depthSweep turns "int4 conditioning at depth" from an argument into a MEASUREMENT
(standing caution: this repo attributed a quality deficit to int4 twice — 625303e, bcadd44 — and
overturned it both times). Same scaled-dense geometry (hd 256/512, K=V globals) at 12/24/48/64
layers, only depth varies. Part A: the floor-vs-depth curve (CPUint4-vs-f32 mean) + the Metal
envelope (Metal-vs-CPUint4 mean). Part B: the FULL 64-layer per-layer trace, to see whether the
smooth-then-steep collapse the 26B showed (0.97→0.73 over 11 layers, then 0.47 over 3) is the
fixture's own near-floor behaviour (explained) or a discontinuity the fixture doesn't reproduce.
Env-gated (loads GB-scale f32 checkpoints). GOINFER_DEPTH_SWEEP=1.
```

## perLayer64

Moved from `backend/metal/gemma4_depth_sweep_test.go` (the comment above `perLayer64`) on 2026-10-09.

```text
perLayer64 captures the 64-layer fixture's per-layer hidden (Metal-int4 vs CPU-int4) at pos 3 and
logs the trace, so its shape can be compared to the 26B's (0.97→0.73→0.26).
```

## TestGemma4EModel_realE2BText.amendment

Moved from `backend/metal/gemma4_emodel_real_test.go` (the comment at the G3 amendment) on 2026-10-09.

```text
G3 amendment (after run 1, docs/completed/task-multimodal-support-2026-10.md): the CPU loads Metal's sidecar too, so
both sides run the same int8-pinned embedding/LM-head/PLE tables. Run 1 loaded the CPU's own e4h sidecar (those
tables at int4), which compared two quantizations rather than two engines on one set of weights.
```

## TestGemma4EModel_realE2BLocalize

Moved from `backend/metal/gemma4_emodel_real_test.go` (the comment above `TestGemma4EModel_realE2BLocalize`) on 2026-10-09.

```text
position 18, CPU gap 7.63% in run 2) localized per layer. Both sides replay the prompt to that position, then the
```

## TestGemma4MoE_noiseFloor

Moved from `backend/metal/gemma4_moe_noisefloor_test.go` (the comment above `TestGemma4MoE_noiseFloor`) on 2026-10-09.

```text
CPU-only (no Metal), so it runs before the gemma4MoeMLP kernels exist. The CUDA MoE fixture had to
be rebuilt once (9275f94) because the original couldn't hold a tolerance — degenerate routing at
68.8% agreement, 0.77 logit floor. A fixture whose int4-vs-f32 logit cosine or routing agreement
sits below the near-tie bar cannot gate Metal regardless of how good the port is; better to learn
that here than after the MoE forward is wired.
```

## TestGemma4MoE_localize.floor

Moved from `backend/metal/gemma4_moe_parity_test.go` (the comment at the worst-layer floor) on 2026-10-09.

```text
(S1.0 amendment, docs/completed/task-multimodal-support-2026-10.md: raised from 0.90 after the dense layer scalar and v_norm fixes, between the before-fix 0.999644 and after-fix 0.999982 readings)
```

## TestGemma4MoE_residentParity.mincos

Moved from `backend/metal/gemma4_moe_parity_test.go` (the comment at the minCos floor) on 2026-10-09.

```text
(S1.0 amendment, docs/completed/task-multimodal-support-2026-10.md: raised from 0.60 after the dense layer scalar and v_norm fixes, between the before-fix 0.872764 and after-fix 0.998690 minCosine readings, s10-both.log and s10-after.log)
```

## TestGemma4TwoGeom_localize.bars

Moved from `backend/metal/gemma4_twogeom_test.go` (the comment at the attribution asserts) on 2026-10-09.

```text
Attribution asserts. Both bars are 0.999 since S1.0's amendment (below). Before it they were 0.95, on the
belief that int4-Metal (f16 group scales) against int4-CPU (f32 scales) floors at ~0.98 per layer; layer 0
read 0.988 with no K=V. That ~0.98 was the two Gemma 4 bugs S1.0 fixed (the dense layer scalar and v_norm),
not quantization: with them fixed, layer 0 reads 1.000000 and layer 1 0.999940. A seam or K=V break (a
misthreaded geometry, the 2x v_norm trap) still craters a layer far below either bar.
(S1.0 amendment, docs/completed/task-multimodal-support-2026-10.md: raised from 0.95 after the dense layer scalar and v_norm fixes, between the before-fix 0.987958 and after-fix 1.000000 readings)
```

## TestGemma4TwoGeom_localize.c1

Moved from `backend/metal/gemma4_twogeom_test.go` (the comment at the layer-1 bar) on 2026-10-09.

```text
(S1.0 amendment, docs/completed/task-multimodal-support-2026-10.md: raised from 0.95 after the dense layer scalar and v_norm fixes, between the before-fix 0.980768 and after-fix 0.999940 readings)
```

## TestGemma4TwoGeom_f16ScaleConfound

Moved from `backend/metal/gemma4_twogeom_test.go` (the comment above `TestGemma4TwoGeom_f16ScaleConfound`) on 2026-10-09.

```text
TestGemma4TwoGeom_f16ScaleConfound isolates ONE candidate for the ~0.98 resident-vs-CPU cosine:
the int4 group-scale representation. The resident backends store scales as f16 (CUDA ws16 / Metal
f16 / WebGPU f16-unpack); the default CPU int4 path keeps them f32. Loading the CPU reference with
GOINFER_INT4_F16_SCALES=1 gives both sides the identical f16 scales, so THIS variable is removed.

FINDING (recorded, not inferred): it moves the floor by ~nothing (0.9806 → ~0.981). So the group
scales are NOT the confound — which is unsurprising in hindsight (f16-rounding a scale is a ~5e-4
perturbation, not the ~2e-2 seen). This comment used to blame the residual ~0.98 on the broader
resident quant path (f16 KV, int8 activations). It was not that: S1.0 (docs/tasks/
task-multimodal-support-2026-10.md) found two Gemma 4 bugs on Metal, the dense layer scalar and v_norm,
and with them fixed this test reads 0.999761 (s10-after.log).

The assertion is a crater backstop only: removing a benign confound must not make things worse and
must not reveal a crater. It deliberately does NOT assert 0.999 — that would encode the falsified
"scales are the confound" hypothesis.
```

## TestGemma4TwoGeom_f16ScaleConfound.floor

Moved from `backend/metal/gemma4_twogeom_test.go` (the comment at the f16-scale floor) on 2026-10-09.

```text
(S1.0 amendment, docs/completed/task-multimodal-support-2026-10.md: raised from 0.95 after the dense layer scalar and v_norm fixes, between the before-fix 0.981251 and after-fix 0.999761 readings) The ~0.98 this
test used to attribute to "the broader resident quant path" was the two Gemma 4 fixes, not quantization.
```

## TestGemma4TwoGeom_residentParity

Moved from `backend/metal/gemma4_twogeom_test.go` (the comment above `TestGemma4TwoGeom_residentParity`) on 2026-10-09.

```text
cosine floor (0.979), NOT Metal's looser inherited gemma3 bar (0.88): a near-tie argmax mismatch
```

## TestGemma4TwoGeom_residentParity.floor

Moved from `backend/metal/gemma4_twogeom_test.go` (the comment at the secondary cosine floor) on 2026-10-09.

```text
SECONDARY, deliberately LOOSE: this cosine is vs the f32-scale CPU, so it floors at the
int4-Metal(f16 scales)-vs-int4-CPU(f32 scales) representation gap (~0.98 on this fixture) — it
cannot detect a small quality regression, only a crater. The SENSITIVE cosine gate is
TestGemma4TwoGeom_f16ScaleConfound, which removes the scale confound. Keep 0.90 here purely as
a "not obviously broken" backstop; do NOT tighten it toward the noise floor (that was the trap).
(S1.0 amendment, docs/completed/task-multimodal-support-2026-10.md: raised from 0.90 after the dense layer scalar and v_norm fixes, between the before-fix 0.981251 and after-fix 0.999761 readings)
```

## TestGemmaConfirmer_MatchedInput

Moved from `backend/metal/gemma_confirmer_test.go` (the comment above `TestGemmaConfirmer_MatchedInput`) on 2026-10-09.

```text
TestGemmaConfirmer_MatchedInput is the Metal half of the matched-input confirmer (the CUDA box's
TestGemmaConfirmerReference assembles the reference; this injects it). It settles the last cut on
Gemma's dormant crater: int4-direct proved the WEIGHTS are not the cause (L0=1.0 but L1 still
craters to 0.640 with byte-identical weights), leaving two candidates —
```

## seedPrompt

Moved from `backend/metal/gemma_parity_test.go` (the comment above `seedPrompt`) on 2026-10-09.

```text
seedPrompt derives the probe from the MODEL'S OWN tokenizer and VERIFIES it by decoding —
never a hardcoded id literal.

This gate used to carry invented ids that nobody had ever decoded. Gemma's read
"<bos>ath হই of carry Bত্ব忽视ardRep" — not Gemma tokens at all — so every Gemma parity number
on either backend was measured on gibberish, and the resulting "Gemma is noisier than the
control" was a rationalization of a confound in the test data. The control's were no better
("The history of_init with a text of a **"): real tokens, near-nonsense text. Flat logits from
nonsense produce exactly the extra near-ties that got blamed on architecture.

Both models now probe the SAME sentence, so they are actually comparable. Encode is used where
the vocab has merge ranks; Gemma's GGUF ships scores instead, so its pieces are looked up
directly — either way the result is decoded back and logged, so a bad prompt cannot hide again.
```

## residentParity

Moved from `backend/metal/gemma_parity_test.go` (the comment above `residentParity`) on 2026-10-09.

```text
observeCos folds one position's logit cosine into the running min. NaN/Inf is COUNTED, never
fed to the `< minCos` reduction: `NaN < x` is false in Go, so a degenerate (NaN) cosine — the
signature of the worst bugs — would otherwise never update minCos and would sail through the
floor as if parity held. This is the exact vacuity parity-coverage-policy.md § Falsifiable
names, and TestParity_NaNCosineFailsTheGate breaks it on purpose to prove this guard fires.
residentParity drives Metal resident decode against the CPU forward in greedy LOCKSTEP — the
shipped metal convention (model_test.go): the CPU's argmax drives both sides, so they walk a
coherent trajectory instead of an arbitrary id sequence full of near-ties.

On the bar: the bar was set when Metal had NO like-for-like CPU reference. BuildResident took an
int8 load and re-quantized it to its own W4A8 (group=32, scale=max/7), which no CPU load
reproduces, so this was int4-GPU vs int8-CPU. CUDA's 3%-near-tie bar does NOT transfer; it
compares int4-vs-int4. Measured here on the KNOWN-GOOD dense path, CUDA's bar fails. That is why
the control is committed: the bar is read off it, not assumed — the same lesson CUDA learned when
a cosine >= 0.999 draft failed its own shipped path. The threshold is the usual bug. Since slice 1
of docs/completed/task-metal-int8-2026-10.md a dense int8 model runs its int8 weights natively, so for
those this is int8 against int8, and TestW8Native_F2 holds the pair to the int4 pair's agreement.
```

## residentParityAt.sink

Moved from `backend/metal/gemma_parity_test.go` (the comment at the <bos> sink skip) on 2026-10-09.

```text
Skip the <bos> sink positions in the metric. Gemma's <bos> is an ATTENTION SINK whose
value vector is trained near-zero (|V| 9.4 vs 129 for an ordinary token), so a cosine
there is dominated by rounding — and the position after it attends to that sink. Both
read as catastrophic (-0.047) while the model is fine: measured dNLL decays 15.9 -> 0.06
nats as real keys accumulate, and it generates " Paris." correctly. Gating on min-cosine
over these positions reported the two places the metric is meaningless.
```

## TestR18InSequence.pair

Moved from `backend/metal/gemv_r18_seq_test.go` (the comment at the pair measurement) on 2026-10-09.

```text
pair: `steps` matched pairs, each a full token then the same token with category c no-op'd (4 = all four),
adjacent in time, so a GPU clock change between measurements cannot land on one side of the difference —
measured 2026-09-26 on the 1.5B, 20-step blocks per side let one block shift wholesale (a rep's summed work
read 4.2 ms against 8-9 in the others). Returns the median full token and the median per-pair difference.
```

## TestGemma3_GeneratesCoherently

Moved from `backend/metal/gen_test.go` (the comment above `TestGemma3_GeneratesCoherently`) on 2026-10-09.

```text
THE decisive test, and the one the debug report wrongly called blocked: does Gemma 3 actually
GENERATE on Metal? Merges are encode-only, so a decode-only vocab is enough to read the
model's own output back. Also reports dNLL of the forced next token — the tokenizer-free
"is it actually broken" metric that argmax (trajectory-sensitive: the same known-good path
scores 15/24 vs 20/24 on different id sets) cannot give.
```

## TestGemma3_GeneratesCoherently.prompt

Moved from `backend/metal/gen_test.go` (the comment at the prompt construction) on 2026-10-09.

```text
Build a REAL prompt from vocab lookups. The gate's inherited ids decode to
"<bos>ath হই of carry Bত্ব忽视ardRep" — they are not valid Gemma tokens, so every parity
number measured with them was measured on nonsense. Encode() is unavailable (decode-only
vocab), but TokenID is enough: SPM marks a leading space with ▁.
```

## TestGPT2ResidentParity

Moved from `backend/metal/gpt2_real_test.go` (the comment above `TestGPT2ResidentParity`) on 2026-10-09.

```text
Dormant until all four features are declared (same pattern as TestGemma3ResidentParity): metal
ships the LayerNorm/non-gated-MLP/learned-pos/out-bias kernels and the encodeLayer/
encodeAttention wiring, but does not yet DECLARE them, so gpt2 still declines to CPU — skip
rather than fail, and residentParity t.Fatals on a decline once the declaration lands (catching
a silent CPU fallback rather than an honest skip).
```

## TestGPT2ResidentParityMetal

Moved from `backend/metal/gpt2_resident_parity_test.go` (the comment above `TestGPT2ResidentParityMetal`) on 2026-10-09.

```text
TestGPT2ResidentParityMetal is a whole-model resident-vs-CPU gate for GPT-2 -- the family that
dispatches layernorm_quant with hasBias=1 (backend/metal/kernels.go; Cohere is the bias-free caller but
does not go resident on Metal at all, declined for unimplemented features [logit-scale,
parallel-block] -- confirmed directly before writing this test). layernorm_quant had NO
whole-model coverage before this (only the isolated TestLayerNormQuant unit-kernel test). Built
specifically because rmsnorm_quant (rounds 7-9) demonstrated that an isolated kernel test can
pass exactly while a real bug still shows up only at the whole-model level -- this closes that
gap for layernorm_quant before any autoresearch candidate touches it. Mirrors
qwen35_resident_parity_test.go's structure, generic (no recurrent-state specifics): resident vs
CPU over many tokens (drift check), then a replay after Reset (KV cache must actually clear,
not merely start empty).
```

## gptoss_kernels_test.go.header

Moved from `backend/metal/gptoss_kernels_test.go` (the comment at the top of the file) on 2026-10-09.

```text
actually ships. FeatAttnSink is now declared for Metal and the resident runs all three end to end
(TestGptOssResidentParity); this file was written before that wiring (D-D01, audit-metal-2026-09-30.md).
```

## TestGptOssMoEDownBias_pagedIndexesBiasByExpert

Moved from `backend/metal/gptoss_kernels_test.go` (the comment above `TestGptOssMoEDownBias_pagedIndexesBiasByExpert`) on 2026-10-09.

```text
C-09: THE PAGED PATH INDEXED THE BIAS TABLE BY THE WEIGHT INDEX.

encodeMoEExpertsPaged substitutes a zero buffer for rIdx so the reused GEMVs read row 0 of a
one-expert slot — correct for the WEIGHTS, which is what the slot holds. But the same index
addressed ml.expDBias / ml.expGuBias, which stay the STACKED all-expert tables, so every routed
expert got expert 0's bias. Finite, plausible, wrong: the class CUDA fixed in d9829ce, here
indexed by a constant zero.

This is the paged shape exactly: one expert's weights staged at slot row 0, the bias table
stacked, and the two indices therefore DIFFERENT. Expert 0's bias is a decoy, so the pre-fix
addressing is not merely inaccurate — it is unmistakable.
```

## TestGptOssResidentParityReal20B

Moved from `backend/metal/gptoss_real20b_test.go` (the comment above `TestGptOssResidentParityReal20B`) on 2026-10-09.

```text
gpt-oss forward on the resident path" on EITHER backend, and 2224441 is the precedent for why
that matters: a declaration made on kernel-level parity was correctly reverted. This is that
```

## TestGptOssResidentParityReal20B.path

Moved from `backend/metal/gptoss_real20b_test.go` (the comment at the asset path) on 2026-10-09.

```text
decoder.AssetPathForTest, NOT modelPath: this used to call modelPath("gpt-oss-20b-MXFP4.gguf"),
which reads GOINFER_MODELS_DIR — a DIFFERENT variable from the one the comment claimed to
honour. It satisfied TestAssetRegistry_noDirectReads (a source-text regex over
os.Getenv(...) of that name, which this call never spelled) while actually bypassing
the registry's real GOINFER_GPTOSS_GGUF override entirely (audit-2026-09-02.md N-41, found
2026-09-11). AssetPathForTest resolves the SAME registry entry decoder's own
TestGptOssSafetensors_vsGGUF uses, and skips with the reason when absent.
```

## TestGptOssResidentParityReal20B.memguard

Moved from `backend/metal/gptoss_real20b_test.go` (the comment at the fits-in-RAM guard) on 2026-10-09.

```text
FITS-IN-RAM GUARD — this test WILL hang a machine without it, and nothing in the engine
stops it. Measured 2026-08-31 on a 16 GB MacBook: loading this 11.28 GB checkpoint on the
Metal resident path drove swap to 35.98 GB of 36 GB (885 MB free), left the process in
uninterruptible I/O wait at 29% CPU with RSS creeping 1.8 -> 2.0 GB over 12 minutes, and
never completed or declined. The resident path has a KV CONTEXT cap (backend/metal/backend.go, the resident context cap)
but NO weight-size feasibility check, so it accepts a model larger than RAM and thrashes.
Keyed on bytes computed here, not on the OS's account of what is free: Darwin's UBC reclaims
under pressure, so "available" reports what survived rather than what can be asked for.
```

## TestGptOssResidentParity

Moved from `backend/metal/gptoss_real_test.go` (the comment above `TestGptOssResidentParity`) on 2026-10-09.

```text
Dormant until FeatAttnSink is declared: metal ships the sink term (kernels.go's `attention`),
the clamped-SwiGLU expert + custom router (moe.go's swiglu_quant_gptoss/route_gptoss) and the
bias-in-combine down projection (gemv_w4a8_moe_wacc_bias), and the moe.go isGptOss wiring, but
does not yet DECLARE the feature — skip rather than fail, and residentParity t.Fatals on a
decline once the declaration lands (catching a silent CPU fallback rather than an honest skip).
```

## gvDeepstackCompare.planted

Moved from `backend/metal/grid_vision_deepstack_test.go` (the comment at the planted defect) on 2026-10-09.

```text
The planted defect: every tap a block late. The tiny tower has three blocks with DeepStack at 0 and 1 (re-pinned
2026-10-07; it had two, so the late tap fell past the end and any refusal counted as red), so the late taps, 1 and 2,
are inside the tower and the defect is measured as a number: it must come back as sets, under the bar.
```

## requireHeavyModel

Moved from `backend/metal/heavytest_test.go` (the comment above `requireHeavyModel`) on 2026-10-09.

```text
The bug this closes: metal's real-model tests decided whether to run by PATH EXISTENCE alone
(os.ExpandEnv("$HOME/models/...") → skip if absent, else Load()). On a box with the model zoo
present, `go test ./metal/` fired them all opportunistically — dozens of GB-scale loads that
blew the 10-minute timeout (and one, TestGemmaBisect_PerLayer, panics on the qwen control's
hidden dim). The asset happening to be on disk is not a request to run a multi-GB test. The
per-test os.Stat skip stays as a second guard, so opting in on a bare box is still harmless.
```

## TestImagePrefillResident_gemma3TwoImagesReal

Moved from `backend/metal/image_prefill_resident_real_test.go` (the comment above `TestImagePrefillResident_gemma3TwoImagesReal`) on 2026-10-09.

```text
differences against the reference and whether each is an R10 near-tie. The first read (2026-10-09) had one that is not
(step 1, " are" 0.819 against "'" 0.143 in the reference), the G-IP4 pattern; whether it is accepted for several images is
the owner's open decision (docs/completed/task-multimodal-support-2026-10.md, S11 step 4). GOINFER_HEAVY_TESTS=1.
```

## TestGemma_Int4DirectContext

Moved from `backend/metal/int4direct_test.go` (the comment above `TestGemma_Int4DirectContext`) on 2026-10-09.

```text
TestGemma_Int4DirectContext validates the int4-direct fix. The default resident path
double-quantizes weights (f32→int8→int4); Gemma's low-magnitude attention contexts amplify the
int8-intermediate drift so the pre-o-proj context craters (cos(Metal,int4-ref) = 0.39/0.52/0.57
at L31-33, L1 already 0.649 — backend/metal/gemma_sublayer_test.go). int4-direct consumes the decoder's
int4 nibbles verbatim (what CUDA does), removing the int8 step. If the mechanism is right, a
resident built from a Quant:"int4" model should produce a context that TRACKS the int4 forward
(goinfer's own int4 == CUDA-int4) instead of cratering.

Success criterion (the CUDA box's): Metal-int4-direct context vs int4-ref ≈ 1.0 (same weights,
faithful kernels), and vs f32-truth ≈ 0.92/0.85/0.91 (the int4-quant bar CUDA also sits at) —
NOT the double-quant path's 0.39.
```

## TestGemma_Int4DirectContext.finding

Moved from `backend/metal/int4direct_test.go` (the comment at the FINDING log) on 2026-10-09.

```text
The FINDING (logged, not a failure): L1 still craters (~0.64), matching the double-quant path's
0.649. int4-direct removed the int8 intermediate and made ZERO difference to the crater — so
the weight double-quant was NOT the cause. With byte-identical weights Metal still diverges
from the CPU int4 forward at L1, which localizes the bug to Metal's reduced-precision COMPUTE
(f16 KV cache / f16 activations), amplified by Gemma's sensitive attention — not the weights.
```

## TestDumpLogitsForBisect

Moved from `backend/metal/logit_dump_test.go` (the comment above `TestDumpLogitsForBisect`) on 2026-10-09.

```text
TestDumpLogitsForBisect writes the resident GPU logits for a fixed 4-token sequence to
$GOINFER_DUMP_LOGITS as raw little-endian float32. It exists to back the 9c Step-1
"byte-identical" claim with an actual BITWISE diff (parent commit vs HEAD), not just a
cosine-vs-CPU threshold: run it on the parent, run it on HEAD, `cmp` the two files. It uses
only BuildResident + ForwardEmb + EmbedResidentForTest — API identical across the refactor —
so the same source compiles and runs on both commits. Skips unless the env var is set.
```

## TestSetAdapter_partialBindErrorReleasesBuffers

Moved from `backend/metal/lora_bind_leak_test.go` (the comment above `TestSetAdapter_partialBindErrorReleasesBuffers`) on 2026-10-09.

```text
TestSetAdapter_partialBindErrorReleasesBuffers gates C-04 (audit-metal-2026-09-12.md):
SetAdapter's conversion loop used to return immediately on the first bad projection, leaving
every earlier layer's already-converted device buffers (A/B plus their uniform buffers) on the
device ledger — referenced by nothing (r.loraLayers/r.loraCached are never set on an error
return), so they leaked until Close. Every failed bind attempt — a bad rank is the easy way to
trigger it, but any mid-loop error does — added to the leak.

llama-tiny (4 layers) lets layer 0 convert cleanly before layer 1's invalid rank fails the bind,
exercising the actual partial-progress path rather than failing on the very first projection.
```

## TestLoRAResidentParityMetal.floor

Moved from `backend/metal/lora_resident_parity_test.go` (the comment above `TestLoRAResidentParityMetal.floor`) on 2026-10-09.

```text
N-14/N-52 (audit-metal-2026-09-12.md, audit-2026-09-10.md): this floor is far looser than
what a correct bind actually measures on this machine — 0.999969 here, 0.998835 on the
armed-executor variant below (both this session's real runs, not a single cherry-picked
number) — so a bug that drops one of the seven per-layer projections could plausibly still
clear 0.95 if that projection's contribution is small relative to total variance; the
vacuousness check below only proves "some effect survives", not "every targeted projection
fired". NOT tightened here: two single-machine runs a few thousandths apart is not enough to
pick a real "measured floor minus noise" number with confidence, and a mis-set tight floor
risks flaking CI on legitimate cross-machine/quantization variance — parked per N-52's own
recommendation, not rejected.
```

## TestMC3Chain_newcomerJoinsLongPrompts

Moved from `backend/metal/mc3_chain_long_test.go` (the comment above `TestMC3Chain_newcomerJoinsLongPrompts`) on 2026-10-09.

```text
TestMC3Chain_newcomerJoinsLongPrompts and TestMC3Chain_stalledConsumerLongPrompts are the two TestMC3Chain_ scenarios
with prompts long enough for the batched pass (100/80 and 90/70 tokens) instead of the step. Their alone runs are
cold and their joint runs reuse the slot the alone run left, so they also pin warm-against-cold identity: before
decoder.PrefillTailExact a warm prompt re-ran its last position through decode where the cold one had used the pass,
and both generations diverged tens of tokens in (A at token 42 of 160, B at 47 of 64). That was first read as an MC3
batching defect; batching is bit-identical (the joint run on a fresh model matches), the cold/warm route was not.
```

## mc3ChainFixture

Moved from `backend/metal/mc3_chain_test.go` (the comment above `mc3ChainFixture`) on 2026-10-09.

```text
The greedy and sampled chains (C-B01 / C-P02) under MC3: a generation alone on the batcher runs the chain with the
resident held across its tokens (decoder's holdSolo), and hands the resident back the first token anyone else wants
it. Before this, every generation on a model with more than one KV slot took an MC3 place, the chains required
mc3 == nil, and serve (2 slots by default on Metal) never ran them (the post-merge peer read, 2026-10-03). These
tests drive production's Generate with the batcher on, which is where that gap hid: the chains' own A/Bs ran with
no batcher at all.
```

## TestMC3Step_qwen3BitIdentical

Moved from `backend/metal/mc3_step_test.go` (the comment above `TestMC3Step_qwen3BitIdentical`) on 2026-10-09.

```text
TestMC3Step_qwen3BitIdentical (E-P07): a Qwen3-shaped model (per-head QK-norm) runs the batched step, and its rows
equal production's single-token forward bit for bit, as TestMC3Step_bitIdentical checks for the qwen2 shape. On the
generated qwen3 fixture by default; under GOINFER_METAL_MC3=1 the identity suite runs on whatever checkpoint
GOINFER_METAL_MC3_MODEL names (the real Qwen3-0.6B read 0 differing values, 2026-10-04).
```

## TestMC5_prefillChunkInvariance.sizes

Moved from `backend/metal/mc5_chunk_invariance_test.go` (the comment above `TestMC5_prefillChunkInvariance.sizes`) on 2026-10-09.

```text
100 and 77 start chunks off the steel kernel's 32-row tiles; a prefix-reuse turn's startPos is arbitrary too. The
aligned sizes cannot see a bug at a tile edge, which shows the same way whole and chunked: with the kernel's causal
limit moved one key, every aligned size still matched bit for bit, and 100 and 77 differed from the first chunk
boundary on (2026-10-01, F-G02). 512 is serve's default chunk. 81 leaves a 28-token tail at position 972: the
step route (E-P01, promptStepOK) must not take a short chunk above the floor, or the tail runs decode's numerics
and differs from the whole pass (measured with the route open there: all 20480 logits).

16, 32 and 48 cross A-P01's GEMM tile selector (gemmTile: 32-token tiles at <= 32 rows, 32-feature tiles for the
narrow GEMMs at <= 64 rows), so their chunks run the smaller tiles where the whole pass runs 64 × 64. Their first
chunk is 64 tokens: a chunk that ends below the fast-prefill floor never reaches the batched pass (it ran
sequentially before E-P01 and on the step kernels since, decode's numerics either way), so it cannot equal it.
```

## TestMellumResidentParity

Moved from `backend/metal/mellum_real_test.go` (the comment above `TestMellumResidentParity`) on 2026-10-09.

```text
TestMellumResidentParity is G11's Metal half — the real-weight successor to the abandoned
synthetic-random-weight attempt. G10 declared FeatRopeMscale
for Metal to unblock gpt-oss's YaRN, which as a documented side effect also admits Mellum onto
the Metal resident path with zero end-to-end validation there. decoder/mellum_slice_test.go
(tag realckpt) already proved goinfer's own CPU forward matches the real HF reference on a
REAL 4-layer weight slice (argmax 417, cosine 1.00000000) — same discipline as
TestGPT2ResidentParity/TestGptOssResidentParity, just pointed at the sliced checkpoint
directory instead of a small full model. Regenerate the slice per a private queue
G11 if it's absent (4 GB, gitignored — only the golden ships).
```

## TestMinistral3ResidentSmokeMetal

Moved from `backend/metal/ministral3_resident_parity_test.go` (the comment above `TestMinistral3ResidentSmokeMetal`) on 2026-10-09.

```text
TestMinistral3ResidentSmokeMetal is G5's FeatAttnTemp row (docs/completed/task-gpu-paths-2026-09.md)
smoke gate: the model actually goes resident and produces finite, non-degenerate output when
the post-RoPE query scale is genuinely exercised (testdata/ministral3-tiny's
AttnTempOrigMaxPos=8, so a 32-token run steps through four distinct scale values, past the
identity-at-short-prompts trap AttnTempBeta's own comment warns about).

This is DELIBERATELY NOT a resident-vs-CPU cosine floor — same finding as G5 row 1's
smollm3-tiny (backend/metal/smollm3_resident_parity_test.go's TestSmolLM3ResidentSmokeMetal has the
full writeup). MEASURED here too, not assumed: with the real fix and with it force-disabled
(qTempScale always 1, i.e. the attn-temp scale silently dropped on every position), the worst
cosine against the CPU reference over 32 tokens was 0.96446 and 0.96525 respectively — a
~0.0008 spread, indistinguishable from noise. testdata/ministral3-tiny is ALSO seeded/synthetic
(the ministral3_tiny pin script (refforward's docs/anchors.md)), so despite its own test file's comment about deliberately
exercising AttnTempOrigMaxPos and a real YaRN mscale ratio nontrivially, int8-on-random-weights
noise still dominates a whole-model resident-vs-CPU comparison at this scale.

The actual correctness gate is decoder.TestAttnTempScale_matchesSequentialFormula — a pure,
backend-agnostic unit test of the exact formula both Model.AttnTempScale (decode) and
Model.AttnTempParams (CUDA's batched prefill, which must recompute it per row device-side)
expose, no GPU, no quantization noise. This test's only job: does declaring FeatAttnTemp let
the model go resident and run without error/NaN.
```

## TestMoEExpertReuseProbe

Moved from `backend/metal/moe_expert_reuse_probe_test.go` (the comment above `TestMoEExpertReuseProbe`) on 2026-10-09.

```text
TestMoEExpertReuseProbe investigates M-05 (audit-metal-2026-09-12.md) cheaply, BEFORE building
the expert-major prefill restructuring it proposes: on a REAL paged MoE resident, run genuine
text through the EXACT path paged MoE prefill already uses today — prefillOK is hard-false for
a paged generic MoE (backend/metal/model.go), so every prompt token already goes through the sequential
per-token decode loop, one router readback + stage per token per layer — and read off the
expert pool's own telemetry (stages / distinctExperts / nE) to see whether an expert-major
regroup (stage each routed expert ONCE per prefill instead of once per token that routes to it)
would converge close to nE (little win left — routing already touches most experts anyway) or
stay far below today's stage count (real cache churn from LRU thrashing, so M-05 is worth
building).

Manual/one-off by design (a real multi-GB checkpoint, several minutes of GPU time) — gated
behind GOINFER_MOE_REUSE_PROBE_CKPT rather than GOINFER_HEAVY_TESTS' usual asset registry, same
convention as TestMoEPrefillMeasure_batchedVsSequential (moe_prefill_measure_test.go). Unlike
that test, this one REQUESTS Metal's own GPU expert-cache paging (Options.MoECacheExperts) with
slots left at 0 (auto-sized, M-13) rather than requiring the whole expert set resident — the
qwen15-moe-a27b shape this repo already has on disk needs ~16.7 GB resident non-paged, which
does not fit a 16 GB Mac at all (confirmed 2026-09-10, ~/models/moe_prefill_measure.log), but
paged only holds N << nE experts per layer.

	GOINFER_MOE_REUSE_PROBE_CKPT=~/models/qwen15-moe-a27b GOINFER_MOE_REUSE_PROBE_M=512 \
	  go test -tags metal ./backend/metal/ -run TestMoEExpertReuseProbe -v -timeout 30m
```

## TestMoE_declinesPrefill

Moved from `backend/metal/moe_model_test.go` (the comment above `TestMoE_declinesPrefill`) on 2026-10-09.

```text
TestMoE_declinesPrefill: MoE moved from the decline side to the admit side on 2026-09-08 (G8
MoE half, docs/completed/task-gpu-paths-2026-09.md) — the f16 MMA prefill path now runs a MoE layer's FFN
row by row off the batched residual, reusing the unchanged per-token decode MoE dispatch chain
(encodeMoERoute/encodeMoEExperts/encodeMoESharedExpert, backend/metal/moe.go); the name is historical
(kept so `git log -p` on it still tells the right story — decoder/gptoss_decline_test.go
precedent). Both MoE and its dense twin must now accept.

Reuses the same identical-experts trick as TestMoE_assemblyVsDense above (8 identical experts +
zeroed shared expert ⇒ MoE FFN is mathematically equal to the dense FFN regardless of routing),
so this also gets a free numeric check that the dst-redirection (moeDst, docs/task-gpu-paths-
2026-09.md) didn't drop or double-count anything: MoE prefill logits must match dense prefill
logits closely, not just both "succeed".
```

## TestMoE_declinesPrefill.gate

Moved from `backend/metal/moe_model_test.go` (the comment above `TestMoE_declinesPrefill.gate`) on 2026-10-09.

```text
This test exercises the ARCH admission (MoE now has a row-by-row FFN path) — not the
bit-identity decline that gates the Metal backend by default (54% divergence, §A2-Metal).
Opt past that outer gate so the arch logic is what's under test.
```

## TestMoEPrefillMeasure_batchedVsSequential

Moved from `backend/metal/moe_prefill_measure_test.go` (the comment above `TestMoEPrefillMeasure_batchedVsSequential`) on 2026-10-09.

```text
TestMoEPrefillMeasure_batchedVsSequential is P-15's real-checkpoint measurement
(audit-2026-09-10): Metal's batched f16-MMA prefill (backend/metal/prefill.go's PrefillLast) has been
default-ON above the 512-token floor for MoE since 306b16b, but §3.2's decision set that
justified default-ON was dense-only — nobody has actually timed the batched path against the
sequential per-token loop on a real, generic (non-Gemma-4) MoE. This times both, directly on
the raw resident (bypassing metalResident's floor/env-var wrapper, which only decides which
path a caller reaches — it does not change either kernel path's own cost), at K ∈ {512, 1024,
2048}.

Manual/one-off by design (real 28.6GB checkpoint, several minutes of GPU time) — gated behind
GOINFER_MOE_PREFILL_CKPT rather than GOINFER_HEAVY_TESTS' usual asset registry, since this is a
measurement script (docs/measurements/), not a correctness gate:

	GOINFER_MOE_PREFILL_CKPT=~/models/qwen15-moe-a27b \
	  go test -tags metal ./backend/metal/ -run TestMoEPrefillMeasure_batchedVsSequential -v -timeout 30m
```

## TestMoECacheExperts_bitExactMetal

Moved from `backend/metal/moecache_bitexact_test.go` (the comment above `TestMoECacheExperts_bitExactMetal`) on 2026-10-09.

```text
TestMoECacheExperts_bitExactMetal is G-1 (docs/completed/task-option-path-admission-2026-10.md §4.3, finding 2, registered
before the code and amended with step 0's mechanism): Metal's expert cache (MoECacheExperts with fewer slots than
experts) is bit-identical to the fully resident load, through the real caller (decoder.Load, then Generate): the
generated tokens, their top-5 log-probabilities, and every layer's K/V.

The reference is the fully resident load with ExactPrefill. A paged model never takes the batched f16 prefill
(paging is never used by prefill), so against the DEFAULT resident load a prompt over the batched-prefill floor
differs by the batched prefill's own tolerance (0.0044 here), which is the gap finding 2 measured; step 0 showed
--exact-prefill alone reproduces it to the last bit and paging adds nothing. Two prompts, under and over the floor;
at top-k, top-k+1 and top-k+2 slots and at all but one, each asserted to have evicted. The generic MoE path
(mixtral-tiny: 8 experts, top-2) and Gemma 4's (gemma4-moe-tiny: 4 experts, top-2) page separately. Each planted
defect (expertPoolDefect) must go red: an evicted slot not restaged, the GPU told the next slot, a neighbour's scales.
```

## TestOptionPathMetal_kvPrecision

Moved from `backend/metal/optiongrid_metal_test.go` (the comment above `TestOptionPathMetal_kvPrecision`) on 2026-10-09.

```text
TestOptionPathMetal_kvPrecision: KVPrecision's resident decode, speculative verify and session
cells. Metal keeps its resident KV at f16 whatever is asked (ResidentKVPrecision says so), so "f16"
must match the baseline exactly; "i8" is lossy, so its decode is held to a cosine floor against the
f16 baseline, its speculative path to exact agreement with its own plain decoding, and its session
reuse to agreement with a cold run of the same turn. Not exactness there: resident prefix reuse on
Metal is not bit-identical to a cold prefill even at f16 (about 0.004 in log-probability on this
model, kernels differing between decode and prefill), and resident_reuse.go does not claim it is.
```

## TestOptionPathMetal_prefillChunk

Moved from `backend/metal/optiongrid_metal_test.go` (the comment above `TestOptionPathMetal_prefillChunk`) on 2026-10-09.

```text
TestOptionPathMetal_prefillChunk: ResidentPrefillChunk under MC3 prefills a long prompt in chunks while
another generation is decoding, and the chunked generation must match the same generation prefilled whole,
with the batcher's prefill-pass count showing the chunks ran.

Chunk 8 and 16 are the regression case (option-path admission finding 3, 2026-10-08): with two KV slots
Metal's batched prefill runs decode rows below a 32-token whole-prompt floor and f16 MMA from it, so a first
chunk under the floor ran on the other kernel class, and the reply differed from the whole prefill by
0.003-0.004 in log-probability: it depended on whether another generation was decoding. mc3Prefill now
raises a chunk below the resident's PrefillKernelFloor to the floor.
```

## TestPageCost_submissionStructure

Moved from `backend/metal/pagecost_measure_test.go` (the comment above `TestPageCost_submissionStructure`) on 2026-10-09.

```text
TestPageCost_submissionStructure is Step-6 Step-0: PRICE what losing the value-independent
pre-encode costs, to decide whether a synchronous Metal expert-paging path is viable or whether
the speculative (prefetch-last-token's-experts) design is mandatory.

HONEST SCOPE (read this before trusting the number): the ask was to measure the GENERIC Mixtral-
class MoE path on a fitting checkpoint. There is NO such checkpoint on this Mac (only gemma4-26b,
which doesn't fit and is the new path), so this measures the SUBMISSION-STRUCTURE cost on a DENSE
model (qwen2.5-1.5b, 28 layers) — the dominant, architecture-independent term (1 command buffer/
token vs ~nL/token). It is a faithful LOWER BOUND on the per-layer MoE regime: MoE adds the router
readback + expert-stage host work at each boundary, which overlaps the GPU-idle gap this already
pays for. It is NOT the MoE-path number and is not reported as one. Option 3 (MTLSharedEvent
handshake — one submit/token + per-layer CPU↔GPU events) needs aikit bindings that don't exist yet;
it is measured only if regime (2) here is expensive enough to matter.

Reports baseline (pipelined pre-encode) and per-layer-submit as tok/s + ms/token, best of 3 warm
runs (first discarded), greedy, same model + prompt. Heavy-gated (loads a ~1 GB checkpoint).
```

## TestPageCost_submissionStructure.baseline

Moved from `backend/metal/pagecost_measure_test.go` (the comment above `TestPageCost_submissionStructure.baseline`) on 2026-10-09.

```text
Baseline is ForwardEmb (INLINE single command buffer/token), NOT ForwardEmbPipe: the pipelined
path runs a persistent executor GOROUTINE, and measuring the inline per-layer regime while that
goroutine is alive contends the single Metal GPU and inflates per-layer (an earlier revision
read +106% that way; clean it is ~+43%). Both regimes measured inline, same conditions. The
encode-ahead OVERLAP that Pipe adds is small here anyway (~1-2%) — decode is GPU-bound, so the
dominant cost is the SUBMISSION STRUCTURE (1 command buffer/token vs ~nL), which this isolates.
```

## TestPageCost_sharedEventReal

Moved from `backend/metal/pagecost_sharedevent_test.go` (the comment above `TestPageCost_sharedEventReal`) on 2026-10-09.

```text
TestPageCost_sharedEventReal is Step-6 Step-0 regime (3) on the REAL forward — the authoritative
measurement that the synthetic aikit probe (backend/webgpu/metal_sharedevent_test.go) understates. It reprices
all three regimes inline on qwen2.5-1.5b so shared-event is directly comparable to baseline and
per-layer-submit. FINDING (2026-08): shared-event handshake (~0.26 ms/boundary) is ≈ per-layer
submit (~0.23 ms/boundary) — recovers ~0%; both synchronous shapes cost ~+45%. Conclusion:
synchronous Metal MoE paging is not viable by either shape → speculative prefetch is the path.

This is the committed, repo-reproducible form of the regime-3 result (was run under a local go.work

	override at Step-0). Run: GOINFER_HEAVY_TESTS=1 GOINFER_HANDSHAKE_PROBE=1 go test ./metal/ \
	  -run TestPageCost_sharedEventReal -v  (loads a ~1 GB checkpoint; needs aikit/gpu >= v0.23.0).
```

## TestPairwiseRoPERealMetal.meanbar

Moved from `backend/metal/pairwise_rope_real_test.go` (the comment above `TestPairwiseRoPERealMetal.meanbar`) on 2026-10-09.

```text
The mean bar is 0.99 for every model but Command-R7B, whose 0.989242 the owner accepted on 2026-10-09 ("close
enough, so it's a go"; docs/completed/task-metal-pairwise-rope-2026-10.md G-PR5). Part C of
docs/completed/task-metal-pairwise-followups-2026-10.md localizes that gap; this floor records the decision, it is
not a measured tolerance.
```

## TestMetalPrefillDecomp.reps

Moved from `backend/metal/prefill_decomp_test.go` (the comment above `TestMetalPrefillDecomp.reps`) on 2026-10-09.

```text
Every repeat of every category that matters, so a wide spread can be traced to its reps
(S0's first run printed medians only, and its two >50% spreads could not be read back).
```

## TestMetalPrefillDecomp.loo

Moved from `backend/metal/prefill_decomp_test.go` (the comment above `TestMetalPrefillDecomp.loo`) on 2026-10-09.

```text
Leave-one-out (GOINFER_METAL_DECOMP_LOO=1): a category timed in its own command buffer ran in two
modes ~2x apart on the MLP GEMMs at K=3900 (S0's first run, 52-55% spreads), and in a stable
all-fast run the categories summed to only 64.6% of the full replay — so an isolated time is not
that kernel's cost inside production. Here each large category's IN-SEQUENCE cost is the full
replay's time minus the time of the same replay with that category's dispatches removed, rep by
rep interleaved. Kernel timing does not depend on the values it reads (no data-dependent
branches), so the stale inputs a removed category leaves behind change no downstream kernel's
work — only the cache and memory state it sees, which is the effect being measured.
```

## TestMetalPrefillDecomp.state

Moved from `backend/metal/prefill_decomp_test.go` (the comment above `TestMetalPrefillDecomp.state`) on 2026-10-09.

```text
Prior-state test (GOINFER_METAL_DECOMP_STATE=1): the MLP GEMMs run ~1.9x slower inside the sequence
than alone, at both K, and alone they flip between two levels ~2x apart. If that tracks the GPU's
RECENT WORKLOAD (a clock/power state) rather than the kernel's inputs, gate/up timed alone should
be slow straight after heavy work and fast after an idle gap. Four conditions, interleaved per rep.
```

## TestPrefillGateVsReference.ctxpin

Moved from `backend/metal/prefill_gate_ref_test.go` (the comment above `TestPrefillGateVsReference.ctxpin`) on 2026-10-09.

```text
Pin ResidentContext to metalCtxCapDefault (4096): the 0 (backend-default) auto-cap sizes ctx off
AVAILABLE MEMORY, not this backend's fixed kernel-score-buffer ceiling, so on a box
with generous free RAM it picks something above metalCtxCapMax and BuildResident
declines outright ("resident context ... exceeds this backend's hard ceiling") —
falling back to CPU/staged, which fails this test's *metalResident type assertion.
4096 comfortably covers every decision/confirm cell here (2026-09-25: this pin used to be metalCtxCapMax,
written when that was 4096; it has been 32768 since 26f64807, so the fit guard priced a 32k KV — ~1.8 GB on
the 1.5B — and refused loads that fit): the
widest, K=3900 + continuationN(64) teacher-forced steps, tops out at pos 3962.
GOINFER_METAL_GATE_QUANT=int8int8 grades the native int8 path (docs/completed/task-metal-int8-2026-10.md, slice
2): an int8int8 load with nativeInt8 on, both arms on its W8 kernels.
```

## runPrefillGateSet.g02

Moved from `backend/metal/prefill_gate_ref_test.go` (the comment above `runPrefillGateSet.g02`) on 2026-10-09.

```text
G-02 (audit-metal-2026-09-12.md): a missing reference file used to silently drop that K
from the pool (runPrefillRefGateCellK returns nil, the loop above just skips appending it) —
so a pooled verdict that says "SHIPS" could rest on fewer decision cells than decisionKs
names, with nothing in the output calling that out unless a reader compares the header's K
list against decisionCells' own count by hand. Observed for real, repeatedly, this same
audit: S set "a" K=512 has no reference file and was pooled over silently in every prior
M-03/M-04 oracle run. A partial decision set is fine to REPORT (re-scoring, deciding=false,
is explicitly "never fails the test on its own" per this function's own doc comment above)
but must not silently DECIDE — Fatalf here, not there, so the message names exactly which K
is missing rather than requiring a reader to diff the header against the cell count.
```

## TestPrefillGate.floor

Moved from `backend/metal/prefill_gate_test.go` (the comment above `TestPrefillGate.floor`) on 2026-10-09.

```text
G-07 (audit-metal-2026-09-12.md): this test's K=256 decision cell used to Fatalf outright —
metalFastPrefillFloor was 512 and nothing here overrode it, so PrefillLast declined before
any comparison ran. The floor has since dropped to 256 (M-02) and then 64 (R3), which clears
K=256 on its own, but disable it explicitly anyway so this test does not silently break
again the next time the floor default moves.
```

## TestPrefillGate.divergence

Moved from `backend/metal/prefill_gate_test.go` (the comment above `TestPrefillGate.divergence`) on 2026-10-09.

```text
G-07 (audit-metal-2026-09-12.md): TestMetalPrefillDivergenceRate, the test that originally
measured this 54%, no longer exists in the tree (superseded by TestPrefillGateVsReference's
pooled §3.2 criteria, which withdrew the exact-as-oracle scoring that number came from) —
the figure itself is historical record, not a live test (docs/ollama-chase.md).
```

## runPrefillGateCell.exact

Moved from `backend/metal/prefill_gate_test.go` (the comment above `runPrefillGateCell.exact`) on 2026-10-09.

```text
EXACT — sequential Forward per token, today's shipped default.

Forward's return is a REUSED buffer (backend/metal/model.go ForwardEmbPipe: "Returns logits[V]
(reused buffer; consume before the next call)") — every capture below is cloned
immediately. Storing the raw slice instead silently aliases whatever the LAST Forward call
in the whole cell wrote, which is exactly the bug this comment is here to stop someone
from reintroducing: it first shipped that way, and the seed and every continuation position
all came back reading the same final buffer, producing a self-contradictory result (a
"42% seed gap" while position 0 of the continuation — which SHOULD be the same comparison —
quietly agreed).
```

## gemmS2Kernels

Moved from `backend/metal/prefill_gemm_s2_test.go` (the comment above `gemmS2Kernels`) on 2026-10-09.

```text
gemmS2Kernels holds R16's prototypes (1-4; prototype 4 became production 2026-09-25) and the retired production
kernel gemm_w4f16_store_r15. It began as R16's first prototype (docs/completed/red-october.md; design in
docs/measurements/metal-prefill-gemm-s2-2026-09-25.md): the int4 prefill GEMM restructured in the shape of
llama.cpp's classic kernel_mul_mm, which S1b measured at >= 2.96 TFLOPS on this machine against the current
gemm_w4f16_store's ~0.75 under sustained load. TEST-ONLY until R16's band is met — nothing in production
compiles it.
```

## TestPrefillParityMoEGatedShared

Moved from `backend/metal/prefill_moe_parity_test.go` (the comment above `TestPrefillParityMoEGatedShared`) on 2026-10-09.

```text
TestPrefillParityMoEGatedShared exercises the OTHER branch encodeMoESharedExpert's
parameterization (this row) must get right: a sigmoid-GATED always-on shared expert
(FeatMoEGatedShared, Qwen2-MoE), not just the ungated GLM/DeepSeek shape the plain mixtral
fixture above never touches at all (mixtral has no shared expert).

The fixtures are the two committed gated-shared tiny checkpoints, both DeltaNet hybrids whose MoE layers take the same
batched shared-expert dispatch (since D-B01). It used to be testdata/tiny-qwen2-moe, a per-machine download whose
moe_intermediate_size of 44 the int4 group of 32 rejects, so BuildResident declined it and the test could only fail.
The cosine bar is 0.999, not the plain MoE test's 0.95: on these fixtures the gate is a small term, and dropping the
sigmoid (gate fixed at 1) still clears 0.95 on qwen35-tiny (0.99813) while reading 0.9998 / 0.9994 unmutated
(measured 2026-10-05). At 0.999 that mutation fails both.
```

## TestPrefillNoNaN

Moved from `backend/metal/prefill_nan_test.go` (the comment above `TestPrefillNoNaN`) on 2026-10-09.

```text
TestPrefillNoNaN asserts the f16-MMA prefill produces finite logits across a range of prompt
lengths — the direct regression gate for the bug where the int8-pinned LM head was run through
the int4 gemm_w4f16 kernel (weights misread as packed nibbles), yielding NaN logits at EVERY M
including the minimal single-tile M=8. Complements TestPrefillParity (which pins the value); a
NaN here is the specific shipped-path failure that a hand-run caught only because no CI ran
Metal against a checkpoint.
```

## TestPrefillRefIdentity

Moved from `backend/metal/prefill_ref_identity_test.go` (the comment above `TestPrefillRefIdentity`) on 2026-10-09.

```text
resident's. A reference generated from the same text lands at the W4A8-vs-CPU level (measured 0.0015–0.072 on
set B's S-K3900); one generated from different text lands orders of magnitude higher (3–18 on set A's). Found
2026-09-25: set A's 2026-09-05 files predate the 2026-09-09 snapshot (metal-decode-attn-r17-2026-09-25.md).
```

## TestPromptHiddenResidentMetal.int4

Moved from `backend/metal/prompthidden_resident_parity_test.go` (the comment above `TestPromptHiddenResidentMetal.int4`) on 2026-10-09.

```text
Both sides run int4. Metal has no int8 GEMV (its decode path reports int8int8 -> int4), so an int8int8 CPU side compares
two quantizations, not two executions: measured 2026-09-30 on this fixture, CPU int8int8 vs Metal read cosine 0.977 with
the adapter merged, while CPU int4 vs Metal int4 reads 0.99985 (0.99998 without it). The adapter-merged tiny weights are
unusually int4-sensitive (CPU f32 vs CPU int4 is 0.980), which is a property of the fixture, not of the resident path.
```

## TestQuantBar_CPUInt4VsInt8

Moved from `backend/metal/quantbar_test.go` (the comment above `TestQuantBar_CPUInt4VsInt8`) on 2026-10-09.

```text
TestQuantBar_CPUInt4VsInt8 answers the question every Metal Gemma parity number has been
unable to: how much of the gap is QUANTIZATION and how much is METAL?

The problem it solves: Metal has no like-for-like CPU reference by design. BuildResident
requires an int8 load and re-quantizes to its own W4A8, so residentParity is always
int4-GPU vs int8-CPU — a comparison that mixes two independent effects. Gemma measures
0.818 there and the control 0.990, and for months that delta was read as "Metal has a Gemma
bug". It might instead be "int4 costs more at Gemma's shape", and the two are indistinguishable
from a single number.

This fork separates them on the CPU alone, no GPU involved. decoder's int4 mode is the near-
exact quantization twin of Metal's resident W4A8: group-32 symmetric weights at scale=maxabs/7
(int4GroupSize, weightmat.go) and an int8 LM head + embedding (quantMode.embedding() pins them —
the same pin Metal ships). Same weights, same activations, same arithmetic class — the ONLY
thing that changes between the two runs is int4-vs-int8. So:

	cpu-int4 vs cpu-int8  =  the cost of the quantization class, at THIS model's shape
	metal    vs cpu-int8  =  that cost + whatever Metal adds

If Gemma's CPU fork lands near its Metal number (~0.82), then 0.818 IS the int4 bar at Gemma's
shape and there is nothing left to fix — the model ships. If the fork comes back ~0.99 while
Metal stays at 0.82, the quantization is exonerated and Metal really does have a Gemma-specific
bug, which reopens the hunt with the suspect list cut in half either way.

Both models run so the control calibrates the subject, per the lesson that a bar must be
measured on this box rather than assumed.
```

## TestQwen35_35B_pagedRuns

Moved from `backend/metal/qwen35_35b_paged_test.go` (the comment above `TestQwen35_35B_pagedRuns`) on 2026-10-09.

```text
WHAT THIS MEASURES AND WHAT IT DOES NOT. Steady-state decode rate through the pager, plus the
staging decomposition (how much of a token is expert I/O). It is NOT a peer comparison: no
Ollama/llama.cpp arm runs here, and the CPU-paged 1.3-1.4 tok/s figure this lane has quoted was
measured in another session on another path, so no ratio against it is computed. See
~/goinfer-bench-logs/PREREGISTERED-qwen35-metal-paging.md for the rule this run was written
against, BEFORE it produced a number.
```

## TestQwen35_35B_cpuPagedBaseline

Moved from `backend/metal/qwen35_35b_paged_test.go` (the comment above `TestQwen35_35B_cpuPagedBaseline`) on 2026-10-09.

```text
TestQwen35_35B_cpuPagedBaseline is the DO-NOTHING ARM for the run above: the same checkpoint,
same box, same session, decoded through the CPU expert pager (StreamWeights, decoder/moepaging.go)
instead of the Metal one. Without it, "Metal paging is faster" would be a cross-session ratio
against a number measured on another day — exactly the comparison this repo's own
docs/completed/task-zeno-compare.md shows can drift 2.6x from machine load alone (kind-3 gemma4 at one identical
config read 1.128 and then 2.917 tok/s).

IT LIVES IN metal/ AND USES NO METAL. That is deliberate: its only reason to exist is to be the
baseline for the Metal number, and a baseline that drifts away from its comparand into another
package (and another run) is how the 1.3-1.4 figure went stale in the first place. Same helpers,
same seed token, same greedy self-feeding trajectory, same token count.
```

## TestR1_laneVsCPU

Moved from `backend/metal/r1_lane_vs_cpu_test.go` (the comment above `TestR1_laneVsCPU`) on 2026-10-09.

```text
TestR1_laneVsCPU is experiment X2 of the R1 (W4F16 decode lane) re-investigation. X1
(r1_gu_reference_test.go) showed that, within the resident int4 model, the f16 lane's gate/up
GEMV sits on the f64 reference and the shipped W4A8 lane is the coarse arm (its single
per-tensor int8 activation scale zeroes 97% of the FFN-26 input at the attention-sink
position). That leaves the one question that decides R1's fate: against an EXTERNAL
reference, is the f16 lane's full-model output better, equal, or worse than W4A8's?

Reference: the CPU backend, Options{Backend:"cpu", Quant:"int8"} — weight-only per-row int8,
f32 activations, exact f64-accumulating attention (GOINFER_CPU_FAST_ATTENTION=0, as
decoder/prefill_ref_gen_test.go forces it). The repo's own S reference is Quant:"" (f32 weights,
~6 GB) and does not fit beside anything on this 16 GB machine today (~5 GB free); "int8" is the
same choice prefill_ref_gen_test.go's d7RefQuant documents for the same reason. It is an
external reference: its weight requantisation differs from Metal's int4-g32, so BOTH Metal arms
carry the same weight-quant noise floor against it and the PAIRED comparison between arms is
what carries information. The CPU int4 path is deliberately NOT used (it quantizes activations).

Teacher-forced, no generation: the same N prompt tokens are fed one per step to the CPU
reference and to each Metal arm; per position we score cosine(logits), KL(softmax(cpu) ||
softmax(arm)) in float64, top-1 agreement and hard flips (decoder.NearTieArgmaxForTest).
Both Metal arms come from ONE model load: the lane is toggled at runtime via
r.decodeLaneW4F16 (canUseF16Lane reads the field on every call); Forward(id,pos) calls
setPos(pos), which rewrites curNKeys=pos+1 and the KV slot for pos, so restarting the arm at
pos 0 is clean (no other per-sequence state accumulates in forwardLogits).

Memory: ONE checkpoint resident at a time — the CPU model is Closed before the Metal load.

	GOINFER_HEAVY_TESTS=1 go test -tags "darwin goinfer_testhooks" ./backend/metal/ -run 'TestR1_laneVsCPU$' -v
```

## TestR2_perLayerCtxDiff

Moved from `backend/metal/r2_ctx_diff_test.go` (the comment above `TestR2_perLayerCtxDiff`) on 2026-10-09.

```text
TestR2_perLayerCtxDiff is the measurement R2's two prior investigations never took
(docs/measurements/r2-attn-fa-2026-09-19.md, r2-attn-fa-followup-2026-09-20.md): they compared
FINAL LOGITS of an attention_fa generation against a shipped-kernel generation, 28 layers and an
int8-activation-quantized pipeline downstream of the kernel under test, on Gaussian-noise
embeddings. The follow-up's own ULP control showed that pipeline is hypersensitive on that input
(a 1-ULP scale nudge flips logits by ~0.9 immediately), so "two clean steps, then a stable
plateau" is consistent with BOTH a real position-linked kernel defect AND a single int8 rounding
flip whose timing happened to line up. This test separates them by comparing the kernels'
OWN outputs (r.ctx) on IDENTICAL inputs, per layer, per decode step:

  - trajectory 1: the shipped kernel end to end via ForwardEmb (the record's reference arm);
  - trajectory 2: a manual per-layer harness with attention_fa OFF on both arms — must match
    trajectory 1 bit-for-bit, or the harness itself is wrong (checked, fatal if not);
  - trajectory 3: attention_fa's trajectory, where at every (step, layer) the shipped kernel is
    run from the same pre-layer residual and KV state first, its ctx and layer output captured,
    the residual restored, then attention_fa run — so |ctxFA - ctxShipped| is a pure kernel
    comparison on identical (q, K, V, nKeys), and |xFA - xShipped| shows where any downstream
    rounding flip lands. The trajectory then continues from attention_fa's own output, so its
    per-step logits reproduce the record's arm exactly.

The runtime toggle is r.decodeAttnFA (canUseAttnFA reads it on every dispatch; pipelines and the
partial buffer are always built) — the same technique R1's root-cause tests used for its lane.
One model load. Prefill length from GOINFER_R2_PREFILL (default 1600, the record's), steps from
GOINFER_R2_STEPS (default 5). If a layer's ctx diverges locally (maxRel > 1e-3, three orders
above f32 reduction noise), that layer's exact inputs and both outputs are dumped to
GOINFER_R2_DUMP_DIR for TestR2_replayDump below.

	GOINFER_HEAVY_TESTS=1 go test -tags "darwin goinfer_testhooks" ./backend/metal/ -run 'TestR2_perLayerCtxDiff$' -v -timeout 20m
```

## runDecodeFidelityGate.identity

Moved from `backend/metal/r2_gate_test.go` (the comment above `runDecodeFidelityGate.identity`) on 2026-10-09.

```text
Prompt identity: the reference files carry no prompt ids, so check the one row both arms share — the
prompt-final logits (reference row 0 vs the batched prefill's seed). A reference generated from different
text lands far above the W4A8 level here. Found 2026-09-25: set A's S-K3900 files (generated 2026-09-05 from
the live docs) predate the 2026-09-09 snapshot the prompts now come from, and 4 of 10 prompts changed inside
the 3900-token window (metal-decode-attn-r17-2026-09-25.md).
```

## TestZZ_residencyProbe

Moved from `backend/metal/residency_probe_test.go` (the comment above `TestZZ_residencyProbe`) on 2026-10-09.

```text
TestZZ_residencyProbe isolates the per-submit RESIDENCY cost that dominates the paged-MoE decode
(~15 ms/boundary of GPU-idle-in-wait, 72× Step-0's 0.213 ms). Three arms separate per-buffer from
per-byte from re-validation, with trivial GPU work (1 thread) and many buffers REFERENCED (bound +
read) per command buffer. Load-bearing result (Arm A): a REPEATED identical set caches — submit[0]
~70 ms, submit[1..] ~0.4 ms — so the cost is the referenced set CHANGING per submit, and pinning
the working set resident once (MTLResidencySet / heap useHeap) collapses it. Arms B/C show the
uncached cost has both a per-buffer term (tracked-allocation count) and a per-byte term. Diagnostic,
not a gate; documents why the residency-set fix is the lever and would flag an OS residency change.
```

## TestS16MRoPEPrefill_real.sidecar

Moved from `backend/metal/s16_mrope_prefill_test.go` (the comment above `TestS16MRoPEPrefill_real.sidecar`) on 2026-10-09.

```text
Through the directory's sidecar when it exists (S18: `<dir>.int4.metal.giw`, what serve's Metal load reads):
its int4 weights are mapped, not held twice, which is what the 2026-10-08 night's live budget (2.80 GB
against 3.77 GB for Qwen2.5-VL) lacked. It generates exactly what the direct load does
(prequant.TestDirSidecar_matchesDirectLoad).
```

## TestS18ShrinkCtxToFit

Moved from `backend/metal/s18_ctx_shrink_test.go` (the comment above `TestS18ShrinkCtxToFit`) on 2026-10-09.

```text
The probe is a Metal load too: a CPU load prices more (it keeps arm64-repacked weights a Metal load does not), which put the budget above the
Metal build's 4096 need on the first try.
```

## TestS9EModelBatched_tiny

Moved from `backend/metal/s9_emodel_batched_test.go` (the comment above `TestS9EModelBatched_tiny`) on 2026-10-09.

```text
TestS9EModelBatched_tiny is G-S9c of S9 step 2 (docs/completed/task-multimodal-support-2026-10.md, registered before any
code): on gemma4-emodel-tiny (6 layers; head dims 32 and 64; 2 KV-shared layers with their own sources and double FFN
width; PLE P=32; layer scalars; v_norm), the f16 batched pass against the S9 layer-major pass (the validated path,
bit-identical to sequential) on one Metal resident. Compared: the last prompt row and 8 decode steps teacher-forced
along the layer-major pass's own greedy tokens; the bar is cosine >= 0.98 with every argmax equal or an R10 near-tie
(amended 2026-10-08 by the owner from the registered 0.9999, which the pass missed at 0.9907/0.9916 with no non-tie
argmax difference: the task doc's G-S9c record has the mechanism; 0.98 sits between that and the nearest defect, 0.94).
Two prompts: the golden 12-token prompt and a synthetic 96-token one, which runs every local layer past its window of 4
and both shared layers over long sources. The batched pass is called directly, so a silent fallback cannot stand in for
it. Each planted defect (emodelBatchDefect) must go red on at least one prompt.
```

## s3Sharpen

Moved from `backend/metal/s3_towers_test.go` (the comment above `s3Sharpen`) on 2026-10-09.

```text
The tiny towers are degenerate along several of the registered defects' axes, and G-S3a's first tiny run showed it:
their biases are all zero (a dropped patch bias cannot show) and Qwen2.5-VL's q/k weights are at init scale (0.02), so
attention is nearly uniform and the scale, RoPE and windowing barely matter (each defect read 0.99999 or better). So,
before comparing, the check sharpens the fixture through the exports' aliasing slices, which the CPU tower reads too:
random biases (s3Sharpen) and q/k projections scaled up (s3Scale), so the attention logits are not near zero; for
Qwen2.5-VL also v and the output projection, whose init scale left attention a negligible share of the residual stream
(defect (3) still read 0.99992 with q/k alone: the tiny tower has one windowed block, then a full one).
```

## TestSAGemv_OutlierRegime

Moved from `backend/metal/sa_outlier_test.go` (the comment above `TestSAGemv_OutlierRegime`) on 2026-10-09.

```text
TestSAGemv_OutlierRegime is the decisive experiment for the Gemma o-proj amplitude bug
(docs/completed/gemma-metal-signflip-bisect.md, Fork 2). The CUDA box showed Metal's o-proj
contribution inflates 2–6× and flips on the secondary channels while CUDA's dp4a stays clean,
and named it a Metal W4A8 GEMV scale bug. TestSAGemvLargeK already proves the kernel correct at
K=4096 — but with a BENIGN random activation. This drives the same production kernel in the
regime that actually triggers the bug: at Gemma's o-proj K=2048, with an activation carrying
ONE massive outlier channel that sets the int8 scale (~558) and crushes every other channel to
near-zero int8 — exactly the post-quant state of the attention context feeding the o-proj.

The CPU reference computes the kernel's OWN formula bit-for-bit (dequant nibble × int8 act ×
f16 group scale × asc). So this isolates the KERNEL from the quant scheme:
  - Metal == CPU here ⇒ the o-proj GEMV arithmetic is FAITHFUL even in the outlier regime, and
    Metal's divergence-vs-CUDA lives upstream (a different attention context) or in the quant
    policy, NOT this kernel — which would redirect the fix.
  - Metal ≠ CPU here ⇒ the kernel mis-handles the outlier regime (group-scale accumulation or
    asc application under extreme dynamic range) — the bug, localized.

Reported per-channel on the crushed rows, because a whole-vector cosine is dominated by the one
massive output and would hide a 6× error on the secondary rows (the sink lesson).
```

## TestSAQVFusion_correctnessAndThroughput

Moved from `backend/metal/sa_qv_fusion_test.go` (the comment above `TestSAQVFusion_correctnessAndThroughput`) on 2026-10-09.

```text
TestSAQVFusion_correctnessAndThroughput is the measurement item #5 of the 9-finding audit
needs before it goes near a production dispatch site: does fusing quant_vec into
gemv_w4a8_sa (gemv_w4a8_sa_qv) actually win, given every threadgroup the fused kernel
launches redoes quant_vec's O(K) amax reduction independently (no cheap way for one
threadgroup to hand a computed scale to another within one Metal dispatch)? Unlike item #4
(the rope2 merge, a genuine reduction in total work), this trades one dispatch launch +
one K-element device-memory round-trip against (N/8 - 1) redundant K-element reductions.

VERDICT (measured, not inspected): roughly NEUTRAL, leaning slightly negative — NOT the win
the audit's dispatch-count estimate implied. Four interleaved runs (see the interleaving
comment below for why non-interleaved gave a false 1.28x win) at real dims: 0.974x, 0.949x,
0.992x, 0.972x speedup — a tight cluster around ~0.97x, i.e. the fused kernel is a few
percent SLOWER, not faster. The redundant per-threadgroup reduction cost roughly cancels the
removed-dispatch savings at this K/N. Kept in the tree as a correctness-proven (bit-identical
to the two-dispatch path) but NOT-production-worthwhile experiment — do not wire this into
model.go on the strength of the dispatch-count argument alone; the wall-clock number doesn't
back it up here.
```

## TestSAQVFusion_correctnessAndThroughput.reps

Moved from `backend/metal/sa_qv_fusion_test.go` (the comment above `TestSAQVFusion_correctnessAndThroughput.reps`) on 2026-10-09.

```text
reps=20: NOT the real per-token count (a real decode token issues far fewer than this per
layer) — chosen to stay clear of a real, separate, pre-existing issue: repeatedly calling
Encoder.Dispatch on the SAME reused buffers hundreds of times in one encoder (via the
general Dispatch path, which rebinds every buffer each call, unlike Run1DBatch's
bind-once-dispatch-many) hits a probabilistic crash unrelated to gemv_w4a8_sa_qv's
correctness (reproduces with the plain two-dispatch pattern alone, no fused kernel
involved, and isn't a hard threshold — it can still fire occasionally even at reps=20).
Worth its own investigation separately; out of scope here.
```

## TestSAQVFusion_correctnessAndThroughput.interleave

Moved from `backend/metal/sa_qv_fusion_test.go` (the comment above `TestSAQVFusion_correctnessAndThroughput.interleave`) on 2026-10-09.

```text
INTERLEAVED, not two separate blocks: measuring "all of A then all of B" confounds the
comparison with whatever changes between the two blocks (thermal ramp, GPU contention
drift) — measured directly here: a first pass with A-then-B block order showed fused
WINNING 1.28x; two immediate re-runs of the same block order showed fused LOSING ~0.47x,
consistently with each other but not with the first run. That is a confound, not a real
effect, and it wouldn't have been visible without deliberately re-running. Alternating A/B
every sample makes drift affect both roughly equally instead of favoring whichever block
happens to run when conditions are better.
```

## TestSink_NormsNotCosines

Moved from `backend/metal/sink_test.go` (the comment above `TestSink_NormsNotCosines`) on 2026-10-09.

```text
Fable's hypothesis: the probe token is <bos> (id 2), Gemma's ATTENTION SINK. Sink V vectors
are trained near-zero (sink K is a strong direction; sink V is a no-op). A cosine between two
near-zero vectors is rounding noise — which would make "layer-1 V cos = -0.047 ⇒ x after
layer 0 is orthogonal" a measurement artifact, not a bug. Every number in the debug report was
a cosine; nobody measured a NORM. So measure norms — and probe a NON-sink token too.
```

## TestZZ_metalSoftcapTokenShare

Moved from `backend/metal/softcap_ab_test.go` (the comment above `TestZZ_metalSoftcapTokenShare`) on 2026-10-09.

```text
TestZZ_metalSoftcapTokenShare loads a real dense Gemma (final-logit softcap, 262k vocab) and times
the full-logits sampling path (ForwardEmb → forwardLogits → finalizeLogits) per token, so the
isolated softcap A/B (BenchmarkSoftcap_gemmaVocab_*: serial ~3.4ms, parallel ~0.86ms) can be
expressed as a share of the token. Opt-in timing diagnostic, not a gate.
```

## TestSpecNgram_copyOnStepVerify

Moved from `backend/metal/spec_multiturn_test.go` (the comment above `TestSpecNgram_copyOnStepVerify`) on 2026-10-09.

```text
Both compared arms reuse the cache's prompt prefix, so both re-decode the prompt's last position. A cold arm would
have prefilled it, and the f16 prefill is not bit-identical to decode: comparing spec against the cold arm is a
cold-against-warm comparison, which on 2026-10-03 diverged at token 105 with attnFADepthFloor at 1024 and was taken
for a spec defect (B-P03's revert, since undone). The cold run is a warm-up only.
```

## TestMetalSnapshotGolden

Moved from `backend/metal/snapshot_golden_test.go` (the comment above `TestMetalSnapshotGolden`) on 2026-10-09.

```text
TestMetalSnapshotGolden is the ABSOLUTE STORED REFERENCE the Metal gate suite otherwise lacks.

Every other Metal gate is self-consistent or tolerance-based: `paged ≡ non-paged` compares one
kernel against itself under different residency (any change to the kernel moves BOTH arms
identically → passes), and `Metal-vs-CPU` is cosine/tolerance (small movements pass by
construction, unavoidable given the f16 scale gap). That whole class — a reduction-WIDTH change
(float sum is non-associative, wired to threadgroup width; see tgReduce* in model.go), a
fused-kernel rewrite, a different accumulation order, a moved scale-application point — is
invisible to those gates. Only a reference that does NOT move when the code moves catches it.

This decodes a FIXED token sequence through the Metal resident path on tiny committed models, to
depths PAST the reduction widths (128 and 256), and byte-compares the logits (sha256) to a committed
golden. It is self-referential: it detects that something moved, not which side is correct — exactly
what's missing. It is MACHINE-PINNED (Metal float results are deterministic run-to-run and across
code versions on a given GPU, but not guaranteed identical across chip families). It WILL go red on
a legitimate improvement — that's the point; regenerate with the refresh flag after verifying the
change is intentional (the same goldens-refresh discipline the CUDA track uses):

	GOINFER_UPDATE_GOLDENS=1 go test -run TestMetalSnapshotGolden ./backend/metal/

N-29: the re-bake this note demanded HAS happened — TestMetalSnapshotGolden reports
6 checkpoints byte-identical on this machine. A standing "EXPECTED TO FAIL" note turns
the suite's only absolute gate into noise: a red here is a REAL drift and must be read
as one. The G-02 history is kept below for provenance, in the past tense.

RE-BAKE DONE (audit G-02, fixed on Linux where this suite cannot run). The checkpoint call now
drives ForwardEmb with the production-scaled embedding row instead of Forward with a raw one, and
Forward/ForwardArgmax now apply the arch embed scale. For `gemma4-dense-scaled` (EmbedScale =
√hidden) that CHANGES the hashed stream — the stored entries pin the pre-fix, non-production
computation, so that CHANGED the hashed stream, and the golden was re-baked accordingly:

	GOINFER_UPDATE_GOLDENS=1 go test -run TestMetalSnapshotGolden ./backend/metal/

`mixtral-tiny` has no embed scale and its entries must NOT move; if they do, something other than
G-02 changed and the re-bake should be refused pending investigation.

Regenerate too on a hardware change (different Mac). Runs on every `go test` for the two
COMMITTED models (mixtral-tiny, llama-attnfa-tiny — no heavy-model dependency, always
available). gemma4-dense-scaled (449 MB) is NOT committed — over GitHub's practical push
limit, unlike the tiny ones — so it's a local-only fixture, built deterministically by
scripts/pin_gemma4_dense_scaled.py (removed; `git show 036f568c1^:scripts/pin_gemma4_dense_scaled.py`
recovers it); when it's absent this test skips it and still fully
checks the other two (keyed comparison, not positional — see below), rather than failing
opaquely or silently losing coverage for the always-available fixtures too (fixed 2026-09-21;
every OTHER consumer of that fixture already skipped gracefully, this test was the outlier).
Coverage: mixtral-tiny is full-causal (attention softmax denom over
>256 keys → the width coupling at multi-iteration depth) + rmsnorm_quant; gemma4-dense-scaled covers
rmsnorm_f32 + qk_norm. llama-attnfa-tiny (added 2026-09-21, R2 golden-coverage follow-up) covers
`attention_fa`, DEFAULT ON past depth 1024 (backend/metal/model.go's attnFADepthFloor, 1536 until B-P03) — the other two
fixtures both fail canUseAttnFA's head_dim==128 guard (8 and 256 respectively) and can never
dispatch it regardless of depth, so this kernel had zero coverage from this suite until this
fixture existed. Its checkpoints straddle the floor exactly (1022 declines, 1023 engages) so an
off-by-one at the boundary is caught, not just steady-state behavior on either side. Union = every
pinned-width reduction kernel plus `attention_fa` this build DISPATCHES.

N-28: this used to claim attention_f32 as well. It is not covered and cannot be — model.go
hard-wires `r.kvF32 = false` and builds kv_store_f32/attention_f32 only inside `if r.kvF32`,
so both are dead code no path reaches. A coverage claim naming a kernel nothing dispatches is
the "a doc comment claiming coverage is not coverage" class: the reader matches the claim to a
plausible kernel name and stops. See §A2-Metal.
prodEmbedRow fills dst with token id's LAYER-0 INPUT exactly as production builds it:
decoder.embedResident dequantizes the embedding row and multiplies by the arch's embed scale
(Gemma's √hidden). Mirroring it here is what makes the golden a reference for the SHIPPED
computation rather than for an entry point production never calls (audit G-02).
```

## TestMetalSnapshotGolden.attnfa

Moved from `backend/metal/snapshot_golden_test.go` (the comment above `TestMetalSnapshotGolden.attnfa`) on 2026-10-09.

```text
R2: attention_fa, DEFAULT ON past attnFADepthFloor=1024 (backend/metal/model.go; 1536 until B-P03). Every other
fixture here has head_dim != 128 (mixtral-tiny: 8, gemma4-dense-scaled: 256), so
canUseAttnFA's hd==128 guard declines on both, regardless of depth — neither can ever
cover this kernel. llama-attnfa-tiny (committed; its generator was removed) is a plain dense
GQA Llama shaped to clear every other guard too (no sandwich/postOnly/parallelBlock/
attnSink/kvI8/lora/MoE/DeltaNet/qGate/window — see canUseAttnFA). Checkpoints straddle
the floor exactly: curNKeys = pos+1, so pos=1022 (curNKeys=1023) is the last declining
position and pos=1023 (curNKeys=1024) is the first engaging one. 900 is a shipped-kernel-only
control below the floor; 1100 confirms the engaged kernel stays stable past the boundary, not
just at it. Re-baked for B-P03's floor move (G-04; it was 1400 / 1534 / 1535 / 1600 at 1536).
```

## TestMetalSnapshotGolden.skip

Moved from `backend/metal/snapshot_golden_test.go` (the comment above `TestMetalSnapshotGolden.skip`) on 2026-10-09.

```text
gemma4-dense-scaled (449 MB) is NOT committed — GitHub's practical push limit is well
under that, so it can't be, unlike mixtral-tiny/llama-attnfa-tiny — and every OTHER
consumer of this fixture (backend/metal/gemma4_dense_scaled_test.go, the cuda/gpu prefill tests,
decoder/gemma4_moe_forward_test.go) already skips gracefully when it's absent, pointing
at scripts/pin_gemma4_dense_scaled.py (deterministic, seed 0; since removed, in git history) to regenerate it. This test
was the one outlier that didn't, so a fresh machine got an opaque t.Fatalf instead of a
clean skip. Skipping one model here must not cost the OTHER (committed, always-available)
fixtures' coverage — see the schema-tolerant comparison below, keyed by (Model,Quant,Depth)
rather than positional/count equality, so mixtral-tiny and llama-attnfa-tiny still get
fully checked on any machine even when this one is locally absent.
```

## TestMetalSpecPrefillRegression

Moved from `backend/metal/spec_prefill_regression_test.go` (the comment above `TestMetalSpecPrefillRegression`) on 2026-10-09.

```text
TestMetalSpecPrefillRegression is the Metal half of the 2026-08-31 speculative-prefill
regression that was measured on CUDA and asserted on Metal by interface only.

THE DEFECT: decoder/model.go's generateInto ingests a prompt through the batched Prefiller
seam (m.resident.(Prefiller).PrefillLast); decoder/spec_ngram.go's genNgramInto instead
loops target.resident.Forward(...) one token at a time. Speculative decode therefore pays a
per-prompt-token cost that plain generation does not, and the gap grows LINEARLY in prompt
length — on CUDA, 2.66 ms/prompt-token, R² 0.9977, which at 839 tokens made the speculative
path 4.1x SLOWER than not speculating at all.

THE GATE IS THE SLOPE, NOT THE RATIO. The spec-vs-off ratio moves with draft acceptance,
which moves with the corpus, so it flaps; the slope of (spec - off) against prompt length is
the defect's signature and is nearly acceptance-independent. Bar: 0.50 ms/prompt-token
(CUDA measured 2.66 with the bug, 0.12 without).

WHY THIS ASSERTS RATHER THAN LOGS: backend/webgpu/spec_ngram_resident_test.go measures the right
quantity and only t.Logf's it — its own header says "speedup is logged per workload" — so a
0.3x printed and failed nothing for six weeks. The slope check below is t.Fatalf.

WHY THE CORPUS IS READ FROM DISK: specWorkloads/ngramWorkloads are hand-written and
deliberately copy-heavy (4-7x the copy density of real code) and only 36-74 tokens long,
which is precisely why a regression that needs LENGTH to show went unseen. This reads real
repository source at run time instead.

METAL-SPECIFIC PRECONDITION — GOINFER_METAL_BATCHED_PREFILL=1 IS MANDATORY HERE, and a green
without it is meaningless. Historically (when this test was written) Metal's PrefillLast
(backend/metal/backend.go) declined by default — Metal's batched prefill was not bit-identical to its
decode path (54% stream divergence, a figure once measured by TestMetalPrefillDivergenceRate,
docs/ollama-chase.md; that test no longer exists — superseded by TestPrefillGateVsReference's
pooled §3.2 criteria, G-07 audit-metal-2026-09-12.md). Batched prefill is now default-ON above
metalFastPrefillFloor (M-06/M-02, same audit), so this override is no longer strictly load-
bearing for a prompt past the floor — kept anyway so this test's precondition never depends on
the floor's current value or default state. Below the floor (or with the override removed),
PrefillLast still declines and generateInto falls through to the same per-token loop the
speculative path already uses, so there would be NO asymmetry to measure and the slope would
come back ~0 for a reason that has nothing to do with the fix. Metal now ALSO implements
ResidentPrefillKV (M-01, same audit: ForwardNoLogits skips the LM head on every prefill token
but the last) — but that lives inside residentPrefillSeed, which genNgramInto already shares
with generateInto (see that call site's own comment), so both arms of THIS test's comparison
benefit from it identically. No new asymmetry: Metal still has exactly one exposure to the
original bug (the batched-vs-per-token prefill seam this test targets), gated behind this
variable.
```

## TestSpecVerifyCurveMetal

Moved from `backend/metal/spec_verify_curve_test.go` (the comment above `TestSpecVerifyCurveMetal`) on 2026-10-09.

```text
CRITICAL, and the reason this needs stating before any number below: `PrefillLast` — the batched
primitive this test times — is NOT bit-identical to decode's int8 path (its f16-MMA activation
path once measured 54% stream divergence, §A2-Metal, docs/ollama-chase.md — historical
record; the test that produced that figure, TestMetalPrefillDivergenceRate, no longer exists,
superseded by TestPrefillGateVsReference's pooled §3.2 criteria, G-07 audit-metal-2026-09-12.md).
PrefillLast is now default-ON above metalFastPrefillFloor for admitted architectures (it declined
by default only historically, when this comment was written); GOINFER_METAL_BATCHED_PREFILL=1
here forces it on regardless of the floor, for exactly the "measurement/TTFT-at-the-cost-of-
exactness" use this test is. So every number this test produces characterizes a kernel that is
NOT currently usable as P10's verify oracle on Metal — P10's own design requires the verify step
to reproduce sequential greedy exactly (00-core's lossless contract). A real Metal P10 leg needs
that bit-identity gap closed FIRST; this test answers "is the timing shape even worth it", not
"is this safe to ship".
```

## TestSwigluQuant_MassiveChannel

Moved from `backend/metal/swiglu_massive_test.go` (the comment above `TestSwigluQuant_MassiveChannel`) on 2026-10-09.

```text
TestSwigluQuant_MassiveChannel isolates the BOS geglu bug (b04d799) to KERNEL vs DATA. The L0
BOS trace found swiglu_quant emitting ~0 for the dominant channel (gate=12.14, up=-18.49, so
geglu should be -224.4). This drives the SHIPPED swiglu_quant (allKernels) with exactly that
value at one channel and small values elsewhere. If the dequantized output there is ~-224 the
kernel is fine and the r.gu data was corrupted upstream; if it's ~0 the kernel itself drops the
massive geglu channel.
```

## skipIfMemoryDeclined

Moved from `backend/metal/testshared_test.go` (the comment above `skipIfMemoryDeclined`) on 2026-10-09.

```text
skipIfMemoryDeclined skips a resident parity test whose resident build the memory guard declined. That is "this machine
does not have the free memory right now", and no forward ran, so it is not a parity result. It used to fail as
"admission says it should be admitted", which `go run ./cmd/gate gpu` reports as "a Metal forward moved":
TestMellumResidentParity did exactly that on 2026-09-30 (needs 4.30 GB; the guard's budget is 70% of live free memory,
about 3.4 GB with the owner's apps open). A skip is still named under the gate's "does NOT cover" list, so the gap
stays visible. Any other decline (a feature or admission mismatch) still fails at the caller.
```

## TestMaxThreadgroupStageBytes

Moved from `backend/metal/tgbudget_test.go` (the comment above `TestMaxThreadgroupStageBytes`) on 2026-10-09.

```text
N-32: DeltaNet's out-proj staging (deltanet.go dispatches dp.valueDim*2) was missing
from this budget, so a model whose value dim exceeds every other staged width passed
the M-11 check and then exceeded the device limit at dispatch. Only these two rows
exercise the new term — without them the fix is ungated, which is where this test was
after the first attempt at adding them silently no-opped.
```

## TestMetalThetaAB

Moved from `backend/metal/theta_ab_test.go` (the comment above `TestMetalThetaAB`) on 2026-10-09.

```text
TestMetalThetaAB — does wiring the MEASURED Theta actually make Metal faster?

Theta was reachable only as 0.5 on every backend, because AdaptiveDepth's
domain was [0,1) and Metal measures 1.006-1.048. Under 0.5 the controller
drafts; under the measured value it declines to draft, because a Metal verify
node costs a full target step (ForwardN is a loop of single-token Forwards, so
T(n) = n*T(1) — measured linear to n=16).

That predicts the speculative path under Theta=0.5 is SLOWER than not
speculating at all on Metal, and that the wired default recovers it by
declining. This measures that rather than asserting it. Three arms, one
prompt, interleaved:

	off        plain Generate, no speculation — the do-nothing arm, which is
	           the whole point: "beats every configuration" means nothing if
	           off wins, and here off is EXPECTED to win against Theta=0.5
	theta=0.5  the shipped-until-now behaviour, forced explicitly
	wired      Theta unset, so verifyTheta() supplies the measured 1.02

The assertion is deliberately weak in one direction and strong in the other:
`wired` must not be materially slower than `off` (it should be within noise of
it, since it declines to draft), and it must beat `theta=0.5`. Nothing here
claims speculation is bad in general — it claims this backend's verify is not
batched, which is exactly what item (2) would change.
```

## TestThetaProbe_Metal

Moved from `backend/metal/theta_probe_test.go` (the comment above `TestThetaProbe_Metal`) on 2026-10-09.

```text
TestThetaProbe_Metal measures Theta — the marginal cost of one extra verify node, in units
of one single-token target step — on the Metal resident path. Method is identical to the
CUDA probe (backend/cuda/theta_probe_test.go) and the CPU control (decoder/theta_probe_test.go) so
the three numbers are directly comparable: seed `depth` positions, then time ForwardN over a
ladder of widths, and take Theta = (least-squares slope of T(n)) / T(1).

decoder/spec_adaptive.go ships Theta = 0.5, calls it the batched-CPU value, and says
"measure it". CPU measured 0.456, CUDA 0.155-0.251. Metal was unmeasured.

WHAT TO EXPECT HERE, AND WHY IT IS NOT THE CUDA STORY. CUDA's low Theta comes from a verify
that streams the weights ONCE for the whole block, so the marginal node is far cheaper than a
step. Metal's ForwardN (backend/metal/resident_adapter.go:metalResident.ForwardN) is NOT a batched kernel — it is a plain loop of
single-token Forward calls. If that is the whole story then T(n) = n*T(1) and Theta ~ 1.0,
which would mean the controller is running Metal on a constant that is too LOW and therefore
OVER-drafting — the opposite direction from CUDA, where 0.5 is too high and under-drafts.
That is a prediction from reading the dispatch, and the point of this test is to measure it
rather than assert it.

TruncateTo is a NO-OP on Metal (backend/metal/resident_adapter.go:metalResident.TruncateTo), unlike CUDA where the probe leans on
it to hold context depth constant between timed calls. It is safe here for the reason its own
comment gives — KV positions are overwritten on write and attention reads only keys[0..pos],
so re-running ForwardN at the same startPos re-attends over the same span. It is called
anyway, so the two probes stay line-for-line comparable.
```

## TestTowerGemmKernel

Moved from `backend/metal/kernels/tower_attn_test.go` (the comment above `TestTowerGemmKernel`) on 2026-10-09.

```text
TestTowerGemmKernel is S17 lever B's kernel gate on Metal (docs/completed/task-multimodal-support-2026-10.md, "S17's
Metal lever B", registered before the code): tower_gemm_w32 and tower_gemm_w16 against a float64 A·Wᵀ + bias from the
f32 inputs, at the towers' projection shapes (rows trimmed so the host reference stays fast) and at edge shapes (M, N
and K off every tile multiple). Bars: every output within 1e-5 (w32: f32 accumulation order only) or 1e-3 (w16: the
weights rounded to f16) of its own Σ|a·w| + |bias|. (The first f16-activation kernel's bar was 2e-3; it passed here
and failed the tower bars, see the doc.) Weights at a tower's scale (σ 0.02), so a dropped bias is far over either bar. Each
planted defect must miss it, on both kernels.

tower_gemm_w8 is G-S18e (S18 on the Mac, registered before the code): int8 weights in groups of 32 with an f32 scale
each, against a float64 reference over the same dequantized weights (float(q)·scale), so the bar is 1e-5 (only the
accumulation differs); its fourth planted defect takes each group's scale from the next group.
```

## TestVLImageTurn_metalResident

Moved from `backend/metal/vl_image_turn_test.go` (the comment above `TestVLImageTurn_metalResident`) on 2026-10-09.

```text
TestVLImageTurn_metalResident is S3's tiny-fixture check (2026-10-07, first run: Gemma 3 8/8 tokens identical,
Qwen2.5-VL 6/8) (docs/completed/task-multimodal-support-2026-10.md): a Gemma 3 and a
Qwen2.5-VL image turn decode on a Metal resident, from the committed tiny checkpoints and their goldens' image
features, against the CPU decoder (both int4). It is the first image turn on a Mac's GPU for either family; the
registered S3 gate is the served turn on the real checkpoints.
```

## TestW8Native_F3_closerToF32

Moved from `backend/metal/w8_native_gate_test.go` (the comment above `TestW8Native_F3_closerToF32`) on 2026-10-09.

```text
TestW8Native_F3_closerToF32 is gate F3: on one token sequence (the prompt, then the CPU f32 model's greedy
continuation, 24 positions), the mean per-position KL(f32 ‖ Metal int8int8) is at most 1.10 × KL(f32 ‖ CPU
int8int8). KL(f32 ‖ Metal int4) is reported beside it. Positions 0 and 1 are left out, as residentParity's cosine
leaves them out. The models load one at a time at a 1024-position context, so a 16 GB Mac holds the f32 reference
only while it runs; by day the fit guard still refused it there (needs ~2.8 GB against a 2.2 GB budget), so F3
runs on the night queue.
```

## TestGenerate_warmRepeatMatchesCold

Moved from `backend/metal/warm_cold_identity_test.go` (the comment above `TestGenerate_warmRepeatMatchesCold`) on 2026-10-09.

```text
TestGenerate_warmRepeatMatchesCold: the same prompt generated twice on one model emits the same tokens, the second time
reusing every cached position but the last. Before decoder.PrefillTailExact, a prompt the cold run had prefilled with
the batched pass ran its last position through decode on the repeat and diverged some tens of tokens later (on the
2-slot fixture, token 42 of 160); TestMC3Chain_newcomerJoinsAndBothMatchAlone met it as an "MC3 identity defect"
because its alone runs were cold and its joint runs warm. Single- and 2-slot models, at 12 tokens (below the 16-token
floor: the exact lane both ways), 40 (the pass on one slot, the step on two) and 100 (the pass), greedy.
```
