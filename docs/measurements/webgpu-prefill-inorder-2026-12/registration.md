# In-order int4 prefill on WebGPU: registration

Written 2026-12-22, before any fidelity reading of this kernel.

**Question.** The tiled int4 prefill product adds a row's group sums in the order of the decode kernel's reduction tree, so that
a batched prefill gives the row-by-row walk's bits. Adding them in index order is faster and gives other bits. Is a prefill
that does so as near the model itself?

**Arms.** Qwen2.5 0.5B Instruct at int4 on two WebGPU residents of one load. Exact: the tree. Candidate: index order. Each
prefills the prompt, then decodes from its own cache, fed the same tokens.

**Reference.** The same checkpoint in float32 on the CPU, and its own greedy tokens.

**Prompts.** `backend/webgpu/attn_fidelity_test.go:prefillOrderSet`: 32 of about 380 rows and 32 of about 1,030, 32 positions
each (the prompt's last row and 31 decode steps), 2,048 positions. Prompt-set hash `385f55e6c01d14c964d1ba3b8382abc32797cdda5d95a1b2ac61052d1dd8a663`.

**Bar.** `internal/fidelity` `NonInferior`, pooled, one-sided alpha 0.05: top-1 agreement no more than 2 points lower, mean KL
no more than 10% higher, hard flips no more than the exact arm's plus twice their square root.

**Pilot.** Eight prompts whose last eight rows reach the candidate reversed. It must fail the bar; if it passes, the gate is void.

**Runs and stopping.** One run of all 64 prompts on Metal (M1 Pro) and one on Vulkan (RTX 2070 SUPER). No prompt is added or
dropped after a reading. A run that stops part way resumes from its log.

**Outcomes.** Both pass: the kernel goes to the maintainer as a possible default, with its speed. Either fails on hard flips, or on
a point estimate past a margin: it does not ship. Either fails only on an interval bound: ambiguous, parked.
