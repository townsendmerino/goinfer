# PF1b and MiniCPM5-MoE on the GPU backends (2026-12-16)

Two device checks on a Ryzen 9 5900XT with an RTX 2070 SUPER (8 GB; NVIDIA driver 620.70.06; Linux 7.3.4), goinfer
`origin/main` `1a29efdd6`. Each ran under the shared timing lock with `go test -v` and an explicit `-timeout`. A desktop session was
logged in (its compositor holds a CUDA context) and the photo server's containers were running; neither was touched. Tests, not
timings: no number here is a speed.

## 1. PF1b on the CUDA slot pool: PASS

PF1b (#1674) stops read-only side calls (the fast alias, `X-Goinfer-KV-Read-Only`, jobs) from evicting an active conversation's KV
slot. Its tests run the CPU session LRU, the recurrent path and a fake resident; none runs a real GPU slot pool. The new
`backend/cuda/kv2_copy_test.go:TestSideCall_cudaReadOnlyKeepsMainSlot` runs two of its cases on the CUDA resident
(qwen2.5-coder-0.5b Q4_K_M at `int4`, two KV slots):

- two read-only side calls, then the main conversation's next turn: it must reuse its whole history (321 tokens) and reply as a cold run
  does;
- three read-only side calls on a full pool: the newer conversation must keep its history (320 tokens).

The serving layer's part (the alias and the header become `KVScope.ReadOnly`) is backend-independent and pinned by
`internal/app/serveapp/side_call_pin_test.go:TestSideCall_fastAliasAndHeaderSetReadOnlyScope`.

```
go test -C backend/cuda -count=1 -timeout 15m -tags 'cuda goinfer_testhooks' -run '^TestSideCall_cudaReadOnlyKeepsMainSlot$' -v .
```

- **Red first** (`logs/pf1b-red.log`): with `kvmgr.Slots.MarkReadOnly` made a no-op locally (side calls no longer marked ephemeral),
  both subtests fail: 0 tokens reused, want 321 and 320.
- **Green** (`logs/pf1b-green.log`): both pass, 6.4 s.

## 2. MiniCPM5-MoE resident parity, CUDA and WebGPU

`docs/hardware-matrix.md` lists MiniCPM5-MoE as resident on CUDA and WebGPU, with no device run recorded on this machine.

**WebGPU (Vulkan on the RTX 2070 SUPER): PASS.** The family's device test,
`backend/webgpu/attn_fidelity_test.go:TestAttnOutputGateResidentParityWebGPU`, run for its minicpm5 cells, decodes 24 positions of
`decoder/testdata/minicpm5-moe-tiny` resident against the CPU at the same quant, at its bars (worst cosine ≥ 0.9999 and relL2 ≤ 0.02
outside the registered near-tie position; that position ≥ 0.95). Argmax agreement was read with a local log line, not committed.

| cell | path | argmax agree | min cosine | worst cosine elsewhere | replay after Reset | plant (AttnGate dropped) |
|---|---|---:|---:|---:|---|---|
| int8int8 | `webgpu:vulkan-resident (int8int8)` | 23/24 | 0.956 (position 9, the registered near-tie) | 0.999977 | holds | worst cos 0.400, argmax 8/24: red |
| int4 | `webgpu:vulkan-resident (int4)` | 24/24 | 0.999968 | 0.999968 | holds | worst cos 0.386, argmax 10/24: red |

```
go test -C backend/webgpu -count=1 -timeout 15m -tags 'gpu goinfer_testhooks' -run '^TestAttnOutputGateResidentParityWebGPU$/minicpm5' -v .
go test -C backend/webgpu -count=1 -timeout 15m -tags 'gpu goinfer_testhooks' -run '^TestAttnOutputGateResidentParityWebGPU$/^planted.*/^minicpm5' -v .
```

**CUDA: the committed tiny fixture cannot go resident.** There is no MiniCPM5 test on CUDA. The generic CUDA resident parity
harness, `backend/cuda/qwen35_resident_parity_test.go:TestQwen35ResidentParityCUDA`, takes an extra checkpoint by environment
(`GOINFER_DNET_CKPT_CUDA`, `GOINFER_DNET_QUANT_CUDA`). It reads 128 positions against the CPU at the same quant. Its bars are worst
cosine ≥ 0.95, drift ≤ 0.02 and an exact replay. On `minicpm5-moe-tiny` the build declines residency at every quant
(`logs/pt10-cuda-{int4,int8int8,int8,f32}.log`):

- int8 experts: `the resident MoE GEMVs are int4-only`;
- int4: `MoE int4 needs moeInter(24) and hidden(32) both multiples of 32`.

The fixture's widths are below the CUDA MoE kernels' alignment, so the CUDA resident path for this family has no committed fixture
that reaches it.

**CUDA on a widened copy (not committed).** `scripts/widen_minicpm5.py` writes a random-weight copy at hidden 64, MoE intermediate
64 and dense intermediate 128. It keeps the same tensor names and attention head shapes, and draws each tensor at the source tensor's own
spread. It goes resident (`cuda-resident (int4)`). Two seeds:

| copy | positions | argmax agree | min cosine | positions under 0.999 | replay after Reset |
|---|---:|---:|---:|---|---|
| seed 20261216 | 128 | 127/128 | 0.593 | position 37 only | exact (1.000000000) |
| seed 7 | 512 | 509/512 | 0.600 | positions 281 and 409 only | exact |

Every other position reads cosine ≥ 0.999, so the harness's "drift" figure (tok1 minus worst) is these isolated points, not a decay.
The harness marks both runs FAIL on its 0.95 floor. The pattern (single positions, different positions on
different weights, no decay, exact replay) is the one the WebGPU test registers as a router near-tie: the resident path quantizes
activations the CPU keeps in f32, and that flips one routed expert. The positions were found with a local log line, not committed.
This was not confirmed by reading the router's margins.

## Open: a CUDA fixture for this family

The CUDA row of `docs/hardware-matrix.md` for MiniCPM5-MoE has no committed device test that reaches it. A widened tiny fixture
(as the widened copy here) with a CUDA cell and a near-tie allowance like the WebGPU test's would give it one. That touches the family's
files, which another session is editing, so it was not done here.
