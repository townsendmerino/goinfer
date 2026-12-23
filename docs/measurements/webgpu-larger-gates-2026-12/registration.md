# Larger fidelity gates for two parked WebGPU kernels: registration

Written 2026-12-22, before any reading on these prompts.

**Question.** Eight-row prefill attention and split-KV decode attention each missed one interval bound on a small prompt set, which their
registrations called ambiguous (`docs/measurements/webgpu-attn-split-2026-12/README.md`; the eight-row reading is in
`docs/measurements/webgpu-prefill-inorder-2026-12/README.md`). With enough prompts to settle it, is each as near the model itself as
the exact kernel it replaces?

**Arms.** Qwen2.5 0.5B Instruct at int4 on WebGPU.
- *Prefill gate.* Exact: prefill that gives the row-by-row walk's bits. Candidate, graded: `in-order+rows`, in-order sums and eight-row
  attention, for passes of every length, as it would ship. `in-order`, today's default, is read beside it and not graded; if its own
  estimate is more than 2 points lower, that goes to the maintainer too.
- *Decode gate.* Exact: the split lane off. Candidate: the lane from 2,048 cached keys. Both continue from one shared prefill.

**Reference.** The same checkpoint in float32 on the CPU, fed its own greedy tokens; every arm is fed the same ones. 32 positions a prompt.

**Prompts.** New ones; none is from an earlier gate, and no earlier reading is pooled with these. `prompts.py` takes them from this
repository's files at commit `1c0f182d757c79499363931648468d01d8904730`, half documents and half Go source, a different file for each.

| Gate | Cells | Prompt-set hash |
|---|---|---|
| Prefill, 200 prompts, 6,400 positions | 70 short (360 to 440 rows), 70 long (960 to 1,100), 60 deep (3,000 to 3,900) | `4ac277dcac02fa147b384464d8098c24489f14c9e266dcad3e27b07197c12118` |
| Decode, 144 prompts, 4,608 positions | 72 floor (2,100 to 2,700 rows), 72 full (4,900 to 5,600) | `052afe8d24b6ddff70d5d835007b0aefa433424180822da072d7b24219e13d4d` |

**Size.** From the spread of the earlier readings, about 200 and 130 prompts pass four times in five if the true loss is the one measured
then (1.32 and 1.25 points).

**Bar.** Unchanged: `internal/fidelity` `NonInferior`, pooled, one-sided alpha 0.05, top-1 agreement at most 2 points lower, mean KL at
most 10% higher, hard flips at most the exact arm's plus twice their square root. Added: no cell's own agreement estimate is more than 2
points lower, so a loss at one length cannot hide in the pool.

**Pilot.** Eight prompts with the earlier gates' planted defects. Each graded candidate must fail; if one passes, its gate is void.

**Runs.** Each gate once on the RTX 2070 SUPER (Vulkan) and once on the M1 Pro (Metal). The prefill gate runs on Metal only if eight-row
attention makes a 1,052-token prefill at least 1.02 times as fast there. No prompt is added or dropped after a reading. A run that stops part
way resumes from its log.

**Outcomes, for each kernel on each adapter.** Every bar met: it goes to the maintainer as a possible default there, with its speed. Any bar
missed: it stays off there, and this kernel is not gated a third time. A second try makes it likelier that a kernel right at the limit
passes once, about one chance in ten instead of one in twenty.
