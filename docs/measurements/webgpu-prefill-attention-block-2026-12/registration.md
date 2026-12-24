# Block attention for int4 prefill on WebGPU: registration

Written 2026-12-23, before any reading on a real model's logits against the float32 reference.

**Question.** `backend/webgpu/internal/wgsl/attn_row_block.go:AttnRowBlockShaderWGSL` scores 16 prompt rows at a time and rounds
differently from the per-row kernel. On top of in-order sums, is int4 prefill as near the model itself with it as with the kernels that
give the row-by-row walk's bits?

**Arms.** Qwen2.5 0.5B Instruct at int4 on WebGPU. Exact: prefill that gives the walk's bits. Candidate, graded: `in-order+block`, for
passes of every length, as it would ship. In-order sums alone, today's default, passed on these prompts on 2026-12-22 and are not read
again.

**Reference.** The same checkpoint in float32 on the CPU, fed its own greedy tokens; both arms are fed the same ones. 32 positions a
prompt.

**Prompts.** The larger prefill set of [2026-12-22](../webgpu-larger-gates-2026-12/registration.md): 200 prompts, 6,400 positions, 70 of
360 to 440 rows, 70 of 960 to 1,100 and 60 of 3,000 to 3,900, prompt-set hash
`4ac277dcac02fa147b384464d8098c24489f14c9e266dcad3e27b07197c12118`. No reading of this kernel was taken on them.

**Bar.** That gate's, unchanged: `internal/fidelity` `NonInferior`, pooled, one-sided alpha 0.05, top-1 agreement at most 2 points lower,
mean KL at most 10% higher, hard flips at most the exact arm's plus twice their square root, and no cell's own agreement estimate more
than 2 points lower.

**Pilot.** Eight prompts with the planted defect. The candidate must fail; if it passes, the gate is void.

**Runs.** Once on the RTX 2070 SUPER (Vulkan) and once on the M1 Pro (Metal). No prompt is added or dropped after a reading. A run that
stops part way resumes from its log.

**Outcomes, on each adapter.** Every bar met, and a 1,052-token prefill at least 1.05 times as fast in 9 of 10 pairs: it becomes the
default there. Any bar missed: it stays off there, and the kernel is not gated again.

## Addendum, 2026-12-23, before any verdict

The kernel now cuts a pass of fewer than 128 rows into blocks of 4 or 8 rows, so that a short pass keeps more of the GPU busy. Every
block size gives the same bits as 16 rows (`TestAttnRowBlock_cutInvariant`, on both adapters), so the graded output is unchanged and
the runs go on.

**Image turns, registered before any reading.** On Vulkan an image turn's prefill runs on the device and takes the same attention, so its
own gate (`TestS12MRoPEFidelity`) is repeated on the RTX 2070 SUPER in its `gate` mode, 49 prompts, with that test's rule as it
stands: agreement at most 2 points lower, KL at most 10% higher, one-sided alpha 0.05, hard flips under the pooled bound. The arms are
the CPU's int4 image prefill uploaded, and the device's. If it fails, block attention is not the default on NVIDIA until an image turn can
keep the per-row kernel.
