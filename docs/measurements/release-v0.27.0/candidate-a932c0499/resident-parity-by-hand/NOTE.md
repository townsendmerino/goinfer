# TestQwen35ResidentParityCUDA, run by hand at `a932c0499`

**Why.** In the GPU gate's cuda-parity cell this test SKIPPED. Its first statement skips unless `GOINFER_DNET_PARITY_CUDA` is set, and the
cell does not set it (its environment is `CGO_ENABLED=0` only). The gate's cuda-parity cell log (`gate_gpu_cuda-parity.json` in the gate's
log directory, not committed) has:

- `--- PASS: TestPrefillG32_q4kShapesMatchDecode (0.35s)`, with `1728 cases, every output bit-equal to the decode kernel's`;
- `qwen35_resident_parity_test.go:30: qwen3.5 DeltaNet resident parity (set GOINFER_DNET_PARITY_CUDA=1)` and
  `--- SKIP: TestQwen35ResidentParityCUDA (0.00s)`.

So the GPU gate at `a932c0499` (and, by the same cell definition, at `55e0d04a6`) did not compare these families' GPU output with the CPU's.

**By hand, with the variable set** (same tags and `CGO_ENABLED=0` as the cell; `go test -count=1 -timeout 9m -tags 'cuda goinfer_testhooks' -v
-run '^TestQwen35ResidentParityCUDA$' ./backend/cuda/`): **PASS, 23 subtests PASS, 0 FAIL, 0 SKIP, 8.43 s** (`resident-parity.log`). The test
decodes 128 fixed tokens through the resident runner and through the CPU, same weight quant, and checks cosine drift (first token minus worst, at most 0.02),
the worst cosine (at least 0.95) and that a replay after `Reset` is identical (self-cosine at least 0.9999999). It also fails the subtest if the model did not go
resident. Every subtest logged `resident decode path: cuda-resident`.

| subtest | quant | worst cosine over 128 tokens | argmax agree | drift | verdict |
|---|---|---|---|---|---|
| qwen3_5-tiny | int8int8 | 0.999919 | 127/128 | 0.0001 | PASS |
| qwen3_5_moe-tiny | int4 | 0.991248 | 127/128 | 0.0087 | PASS |
| olmicro-tiny | int4 | 0.981931 | 117/128 | 0.0175 | PASS |
| lfm3-tiny | int4 | 0.991717 | 121/128 | 0.0079 | PASS |
| spark2-5-tiny | int4 | 0.999875 | 126/128 | 0.0001 | PASS |
| glm4-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| exaone4-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| olmo2-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| granitemoe-tiny | int4 | 0.999980 | 128/128 | 0.0000 | PASS |
| starcoder2-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| gpt-bigcode-tiny | int4 | 0.999929 | 128/128 | 0.0001 | PASS |
| qwen1-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| arcee-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| seed-oss-tiny | int4 | 0.999997 | 128/128 | 0.0000 | PASS |
| ernie4-5-tiny | int4 | 0.999877 | 128/128 | 0.0001 | PASS |
| helium-tiny | int4 | 0.999967 | 128/128 | 0.0000 | PASS |
| stablelm-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| olmo-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| hunyuan-dense-tiny | int4 | 1.000000 | 128/128 | 0.0000 | PASS |
| olmoe-tiny | int4 | 0.997801 | 126/128 | 0.0022 | PASS |
| dots1-tiny | int4 | 0.999991 | 128/128 | 0.0000 | PASS |
| glm1-tiny | int4 | 0.999957 | 128/128 | 0.0000 | PASS |
| hunyuan-moe-tiny | int4 | 0.999925 | 128/128 | 0.0001 | PASS |

Every subtest's replay after `Reset` had self-cosine 1.000000000. Read with care: `olmicro-tiny` passes with a drift of 0.0175 against the 0.02
bar and 117 of 128 argmax agreements, the lowest figures in the table; `lfm3-tiny` (121/128) and `qwen3_5_moe-tiny` and `olmoe-tiny` follow. These are
int4 weights against an int4 CPU arm, so the gap is activation rounding, as the test's own comment says. No bar, fixture or flag was changed.
The log has one `[resident] BuildResident declined ... MoE experts are "int8"/"int8"` warning line in the first (dense, int8int8) subtest, and the same
line in the LFM2 run below; both subtests then logged `cuda-resident` and passed the test's own resident check. Where that line comes from was not traced.

**LFM2 (no code change).** The tree has a tiny LFM2 checkpoint, `testdata/lfm2-tiny` (`model_type` `lfm2`; the 23 subtests include `lfm3-tiny`, which is
LFM3, not LFM2). It goes through the test's `env` subtest with `GOINFER_DNET_CKPT_CUDA=<worktree>/testdata/lfm2-tiny` (the subtest runs it at int8int8),
`-run '^TestQwen35ResidentParityCUDA$/^env$'`: **PASS** (1.30 s), `resident decode path: cuda-resident (int8int8)`, worst cosine 0.999952 over 128 tokens,
argmax agree 128/128, drift 0.0000, replay self-cosine 1.000000000 (`resident-parity-lfm2-env.log`). This is a tiny fixture at int8int8 only; the
CUDA hardware table's LFM2 cell would also want the quant the product serves it at, which this run did not test.

**Aion 1.0 Instruct.** No CUDA test compares it with the CPU. The only tests naming Aion are `decoder/aion_instruct_test.go`
(`TestAionInstructTiny_textParity`, CPU forward against a Hugging Face golden), the capability matrix and the family registry. `backend/cuda`'s
`demandDirs` glob reads the root `testdata/`, which has no Aion directory, and it compares a memory-demand report, not logits. Its tiny fixture,
`decoder/testdata/aion-instruct-tiny`, can be fed to the same `env` subtest with no code change; run 3, below, does that.

**Aion 1.0 Instruct, through the same `env` subtest (run 3, no code change).** `decoder/testdata/aion-instruct-tiny` is tracked in git
(`git ls-files` lists its `config.json` and `model.safetensors`; `git check-ignore` matches neither), and the worktree was clean at `a932c0499`, so the
fixture is the committed one. With `GOINFER_DNET_PARITY_CUDA=1`, `GOINFER_DNET_CKPT_CUDA=<worktree>/decoder/testdata/aion-instruct-tiny`,
`CGO_ENABLED=0`, tags `cuda goinfer_testhooks` and `-run '^TestQwen35ResidentParityCUDA$/^env$' -v -count=1 -timeout 9m`, under the exclusive timing lock:
**PASS** (1.36 s; `resident-parity-aion-env.log`). Decode path line: `resident decode path: cuda-resident (int8int8)`. Worst cosine over 128 tokens 0.999823
(tok1 1.000000, drift 0.0002), argmax agree 128/128, replay after `Reset` self-cosine 1.000000000; the lowest of the per-token readings the log prints (tokens 1, 2, 4, 8, 16, 64 and 128) is 0.999882, at token 128.
This is a tiny fixture at int8int8, the quant the `env` subtest uses, and not the 2.3B model or the quant the product serves it at. No CUDA test names Aion, so
this run is the only CUDA-versus-CPU comparison of the family at this commit. The same `BuildResident declined ... MoE experts are "int8"/"int8"` warning line
appears here, byte for byte as in the LFM2 run, before any line about this model, and the model still went resident; Aion has no experts, so the line is not about
this checkpoint. Its origin was not traced.
