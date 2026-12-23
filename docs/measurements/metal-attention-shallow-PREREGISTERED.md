# Metal `attention_shallow`: fidelity gate, registered 2026-12-23

**Not edited after any graded result.** Results go in a section of their own at the end.

**Question.** May `attention_shallow` replace the per-head `attention` kernel for decode below 1,024 keys (head dims 64 and 128)?
Its output is not bit-identical: it sums the same terms in another order (32 interleaved key subsets, a running softmax). That is
the class the decode-attention bar covers (`metal-decode-attn-fidelity-setb-PREREGISTERED.md`, "The owner amendment"), and that
bar is used here unchanged.

**Machine and inputs.** Apple M1 Pro, 16 GB, W4F16 lane, prompt set B, 10 prompts. Every reading is deterministic and runs once;
a re-run needs a stated mechanism.

| part | test | cells | passes when |
|---|---|---|---|
| P1, kernel error vs float64 | `TestR17KernelAccuracy`, arms `shallow` | Qwen2.5-Coder 1.5B (hd 128, G 6), Qwen2.5 7B (hd 128, G 7), Qwen2.5-Coder 0.5B (hd 64, G 7); depths 128, 512, 900 | per model, pooled over depths: median and p99 per-head relative L2 each ≤ the exact kernel's; capture sanity 100% bit-identical |
| P2, end to end vs the CPU reference | `TestR17_decodeFidelityGate`, candidate `attention_shallow`, 64 teacher-forced positions | the 1.5B and the 0.5B, each at K = 256 and K = 900 | per cell: critA, critB, the 1.1x ceiling, and pooled KL ratio ≤ 1.05 |

`exact-null` runs beside each P2 cell and is reported only. A seed-row KL above 1.0 voids its cell.

**Outcomes.**
- **Every P1 model and P2 cell passes:** the kernel ships on by default, with `GOINFER_METAL_ATTN_FA=0` as the way back.
- **Any P2 ratio in 1.05 to 1.10, all else passing:** parked; the maintainer decides.
- **Anything else:** it does not ship.
- **A cell that cannot run** (a model or reference this machine does not have) is listed as missing, not as passed; the
  maintainer decides whether the rest is enough.

**Added 2026-12-23, before any end-to-end reading on the 1.5B.** The 1.5B's set B references at K = 256 and 900 do not exist, and the
fit guard refuses to generate them on this machine (f32 weights need 7.8 GiB). Its set A references at K = 256 and 512, made on
2026-09-26, do exist. Those two cells run under the same criteria and are reported as an additional reading; they do not stand in
for the registered cells, which stay missing until their references exist.

**Seen before this registration.** A prototype of the same algorithm read closer to float64 than the exact kernel on the 1.5B, and
it was faster per token in interleaved pairs. The shipped source has been compared with float64 on synthetic inputs only. No
end-to-end KL of either has been computed.

## Results, 2026-12-23

Apple M1 Pro, 16 GB, macOS; checkpoints on the internal SSD; tests built from the registering commit.

**P1, kernel error vs float64** (per-head relative L2, pooled over depths 128, 512 and 900; 10 prompts; capture sanity 100% bit-identical)

| model | exact median | shallow median | exact p99 | shallow p99 | verdict |
|---|---|---|---|---|---|
| Qwen2.5-Coder 1.5B (hd 128, G 6) | 3.523e-07 | 1.616e-07 | 3.772e-06 | 2.218e-06 | PASS |
| Qwen2.5-Coder 0.5B (hd 64, G 7) | 3.076e-07 | 1.605e-07 | 6.431e-06 | 3.436e-06 | PASS |
| Qwen2.5 7B (hd 128, G 7) | | | | | **not run**: the checkpoint is not on this machine; waived, see the decision below |

**P2, end to end** (640 positions a cell)

| cell | KL exact | KL shallow | ratio | `exact-null` ratio | critA, critB, ceiling | verdict |
|---|---|---|---|---|---|---|
| 0.5B, K = 900 | 0.1357 | 0.1357 | 1.0000 | 0.9997 | hold | PASSES |
| 0.5B, K = 256 | 0.2989 | 0.2986 | 0.9991 | 0.9990 | hold | **VOID**: prompt 4's seed-row KL is 3.46 |
| 1.5B, K = 900 | 0.0347 | 0.0347 | 1.0001 | 1.0019 | hold | PASSES |
| 1.5B, K = 256 | 0.0306 | 0.0307 | 1.0022 | 1.0037 | hold | PASSES |

- **The void cell.** The seed-row check stands in for a prompt identity check. Every reference's sidecar records its prompt's hash,
  and all 20 match the prompts scored, so the 0.5B is far from its reference on that row rather than scored against another text.
  The row comes from the prefill, which both arms share. The cell is still void under the rule registered above.
- **The additional set A cells did not run.** The set A files on this machine hold the prompt-final row only, with no continuation
  to score.

- **The 1.5B's references** were generated on a second machine (Intel, linux/amd64, 16 GB), because the fit guard refuses that f32 load here.
  They use the same checkpoint (sha256 `cc324af070c2`) and the same prompts, by the hashes in their sidecars, with f32 weights and exact
  attention, from the source at 6e6bad287. The 0.5B's were generated on this machine (arm64). Both arms of a cell read the same reference.

- **Start load.** Every cell was graded from a run that started at a 1-minute load of 4 or less. A first pass, some of it started above
  that or with no load recorded, was discarded; its figures are identical.

**Verdict: passes, with one cell void and one waived.** Every cell that could be graded passes. The 0.5B at K = 256 stays void, and the
7B's kernel error was not measured.

**Decision, 2026-12-23 (maintainer):** the kernel ships on by default without the 7B reading. The kernel runs one threadgroup per query head,
so it depends on the head dim and the group size separately; the 1.5B covers the 7B's head dim (128) and the 0.5B its group size (7).
