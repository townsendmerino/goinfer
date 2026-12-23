# Faster int4 prefill on WebGPU: registration

Written 2026-12-22, before any fidelity reading of these kernels. Amended the same day, still before any reading, to add the
second candidate.

**Question.** The tiled int4 prefill product adds a row's group sums in the order of the decode kernel's reduction tree, and prefill
attention gives each query row its own workgroup, so that a batched prefill gives the row-by-row walk's bits. Two faster forms give
other bits. Is a prefill that uses them as near the model itself?

**Arms.** Qwen2.5 0.5B Instruct at int4 on three WebGPU residents of one load. Exact: as shipped. Candidate 1, `in-order`: group sums
in index order. Candidate 2, `in-order+rows`: that, and attention at eight query rows a workgroup. Each prefills the prompt, then
decodes from its own cache, fed the same tokens.

**Reference.** The same checkpoint in float32 on the CPU, and its own greedy tokens.

**Prompts.** `backend/webgpu/attn_fidelity_test.go:prefillOrderSet`: 32 of about 380 rows and 32 of about 1,030, 32 positions
each (the prompt's last row and 31 decode steps), 2,048 positions. Prompt-set hash `385f55e6c01d14c964d1ba3b8382abc32797cdda5d95a1b2ac61052d1dd8a663`.

**Bar.** `internal/fidelity` `NonInferior`, pooled, one-sided alpha 0.05: top-1 agreement no more than 2 points lower, mean KL
no more than 10% higher, hard flips no more than the exact arm's plus twice their square root. The candidates are graded in order:
candidate 2 counts only where candidate 1 passes, so alpha is not split.

**Pilot.** Eight prompts whose last eight rows reach both candidates reversed. Both must fail the bar; if either passes, the gate is
void.

**Runs and stopping.** One run of all 64 prompts on Metal (M1 Pro) and one on Vulkan (RTX 2070 SUPER). No prompt is added or
dropped after a reading. A run that stops part way resumes from its log.

**Outcomes, for each candidate.** Both adapters pass: it goes to the maintainer as a possible default, with its speed. Either fails on
hard flips, or on a point estimate past a margin: it does not ship. Either fails only on an interval bound: ambiguous, parked.

## Addendum, 2026-12-22: the form to ship, before any reading of it

The maintainer decided that `in-order` becomes the default on NVIDIA and Metal. The form to ship differs from the one graded above in
one way. A pass of 16 rows or fewer, and the output head, also sum in index order (`GemmRowsW4A8InOrderShaderWGSL`), so that a
prompt's rows do not depend on how it was cut into passes. Twelve of the 64 prompts end in such a pass, of 5 to 15 rows.

The gate is repeated with the same prompts, reference, bar, pilot and stopping rule, for `in-order` only, once on each adapter. An
adapter where it fails keeps the exact sums.

**Image turns, registered before any reading.** On Vulkan an image turn's prefill runs on the device and takes the same sums, and its own
gate (`TestS12MRoPEFidelity`, October 2026) read the exact order. It is repeated on the NVIDIA card in its `gate` mode, 49 prompts, with
that gate's rule as it stands in the test: agreement at most 2 points lower, KL at most 10% higher, one-sided alpha 0.05, hard flips under
the pooled bound. The arms are the CPU's int4 image prefill uploaded, and the device's. If it fails, in-order sums do not become the
default on NVIDIA until an image turn can keep the exact ones.

## Addendum, 2026-12-23: Intel, before any reading there

Intel adapters still sum in the decode kernel's order. The faster staged form of the tiled product
(`backend/webgpu/internal/wgsl/gemm_w4_form.go:W4DotHalf`) is slower than the shipped one in that order and faster in index order, so
Intel gains from it only with in-order sums. The gate is repeated for `in-order` on one Intel adapter (Iris Plus 645, Vulkan) with
the same prompts, reference, bar, pilot and stopping rule. The candidate uses the staged form; every in-order form gives the same bits
(`TestW4InOrder`).

A pass goes to the maintainer as a possible default for Intel. A failure on hard flips or past a margin: Intel keeps its order. A
failure on an interval bound only: ambiguous, parked.
