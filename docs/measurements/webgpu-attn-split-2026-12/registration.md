# Split-KV decode attention on WebGPU: registration

Written 2026-12-22, before any fidelity reading of this lane.

**Question.** From 2,048 cached keys on, WebGPU decode attention can split a head's keys over 32 workgroups and merge their
partial softmaxes. That reorders the sums, so its output is not bit-identical to the exact kernel's. Is it as near the model
itself as the exact kernel is?

**Arms.** Qwen2.5 0.5B Instruct at int4 on the WebGPU resident, one load. Exact: the lane off. Candidate: the lane at its floor
of 2,048 keys. Both continue from one shared prefill and are fed the same tokens.

**Reference.** The same checkpoint in float32 on the CPU, and its own greedy tokens.

**Prompts.** `backend/webgpu/attn_fidelity_test.go:attnSplitFidelitySet`: 32 of 2,423 to 2,458 rows and 8 of 5,225 to 5,231, 32
decode steps each, 1,280 positions. Prompt-set hash `049d2a1f3f478d3876d10415d7e5ddca364208dfb70c9e2156385bdeba302802`.

**Bar.** `internal/fidelity` `NonInferior`, pooled, one-sided alpha 0.05, the margins the wide-head WebGPU attention gate used:
top-1 agreement no more than 2 points lower, mean KL no more than 10% higher, hard flips no more than the exact arm's plus twice
their square root.

**Pilot.** Eight prompts with the candidate fed the token before the right one. It must fail the bar; if it passes, the gate is void.

**Runs and stopping.** One run of all 40 prompts on Metal (M1 Pro) and one on Vulkan (RTX 2070 SUPER). No prompt is added or
dropped after a reading. A run that stops part way resumes from its log.

**Outcomes.** Both pass: the lane goes to the maintainer as a default from 2,048 keys, with its speed and memory. Either fails on
hard flips, or on a point estimate past a margin: the lane does not ship. Either fails only on an interval bound: ambiguous, parked.
