# PT9a: the Qwen4-35B-A3B four-layer slice check against the released weights (2026-12-13, nobara)

**Status: AGREES.** On the released weights, goinfer's four-layer slice matches transformers' float32 forward: last-logit
cosine 1.00000000, the same argmax, and the same 8-token greedy continuation (19:45 PST). The first run stopped at
goinfer's fit guard ("Where it stopped", below). Francis chose to fix the estimate (PR #1750), and the run after it is
"Result".

**Why.** PT9a: a slice check against the released weights, before anything else is built on the Qwen 4 forward pass.
`testdata/parity/qwen4_moe.json` validates the family on a tiny random golden only (`experimental`, `tiny-golden`). The
precedent is `decoder/qwen3next_slice_test.go:TestQwen3NextSlice_realWeightOracle`.

## What was done

- **Download** (the maintainer's yes of 2026-12-11; the index checked first). A four-layer slice needs 16 of the 33
  shards: 1 to 13 and 31 to 33, 58.8 GB of 113.6 GB. Shards 1 to 11 are mostly layer 1's PLE n-gram table. The
  repository (`Qwen/Qwen4-35B-A3B` at `c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0) is not gated. The 16
  shards and every non-weight file went to `~/models/qwen4-35b-a3b` between 17:48 and 17:55 PST, and every shard's size
  matches the repository listing. `/home` had 186 GB free before, 144 GB after the download and 110 GB after the slice.
  [`logs/download.log`](logs/download.log); the index is [`model.safetensors.index.json`](model.safetensors.index.json).
- **The slice** ([`cut_slice.py`](cut_slice.py), 17:58 to 18:01 PST): text layers [0,4) plus every
  `model.language_model.*` tensor outside the layer stack and `lm_head.weight`, copied byte for byte into one
  `model.safetensors` (238 tensors, 49.84 GB) at `~/models/qwen4-35b-a3b-slice4`. The vision tower and the MTP head are
  left out. The config is the released one with `text_config.num_hidden_layers` 4 and `layer_types` cut to four (sha256
  `fd46dfcb…`). Layers 0 to 2 are Gated DeltaNet and layer 3 is QSA attention. Layer index 1 carries the PLE
  (`ple_layer_ids` [2] is 1-indexed; the checkpoint stores the table as `layers.1.ple`, in 128 `ngram_embedding.shard_<k>`
  blocks, 160,003,584 rows of 128).
- **The reference** ([`ref_slice.py`](ref_slice.py), [`logs/ref.log`](logs/ref.log)). It runs transformers 5.27.1's own
  `Qwen4MoeForCausalLM`, torch 2.14.0+cpu, in float32 (safetensors 0.8.0, tokenizers 0.23.3, accelerate 1.16.0, Python
  3.14.10, in its own venv). Every tensor is loaded by name, and a missing or unexpected tensor stops it. There is one
  substitution, of storage only. `from_pretrained` concatenates the 128 table blocks on the CPU, which by
  transformers' own comment needs a temporary buffer the table's size; with the rest in float32 that does not fit 62 GB.
  So the table's `nn.Embedding` is replaced by a gather of the same rows from the memory-mapped bf16 blocks, in the
  numeric block order transformers concatenates them, widened to float32. The n-gram buffers stored in the checkpoint
  (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`) equal the ones the module computes in
  `__init__`. The transformers config class reads the released `full_attention` layer type as `indexed_attention`.
  The prompt is 21 tokens; argmax 68626; greedy continuation `[68626, 105461, 83455, 76145, 185310, 9882, 105119,
  184973]` (each step recomputed from the prompt, no cache); the last position's output of each recorded decoder layer
  (5 × 8,192: the four 2,048 streams) is kept for placing a disagreement. Golden
  `decoder/testdata/qwen4_moe_slice_golden.json.gz`, sha256 `c9b62a33…`, 2.5 MB.
- **The test**, `decoder/qwen4_slice_test.go:TestQwen4Slice_realWeightOracle` (`realckpt`, heavy). It asserts the
  coverage it claims: 3 DeltaNet then 1 QSA layer with its indexer, the PLE on layer 1 only and paged from the 128
  blocks, 256 experts top-8, 4 streams. Then the last-logit cosine of at least 0.9999, the argmax and the continuation,
  as the precedent does. The slice directory is a symlink to `~/models` and is not tracked.

## Where it stopped

goinfer refused the load ([`logs/gotest.log`](logs/gotest.log), 18:05 PST):

> qwen4-moe-slice needs ~92.84 GiB resident at quant f32 + 4.00 GiB KV = 96.84 GiB; this machine currently has
> 54.98 GiB of memory available (budget 38.48 GiB = 70% of that).

The 92.84 GiB counts the n-gram table as resident float32: 160,003,584 × 128 × 4 bytes is 76.3 GiB, and the slice's other
tensors at float32 are about 16.6 GiB. The safetensors estimate (`decoder/fitguard.go:estimateSafetensorsWeightBytes`)
prices every tensor in the directory by its shape. The Qwen 4 loader does not hold that table: above
`internal/runtime/wbuild/weights_qwen4.go:qwen4InMemoryNgramLimit` it pages the rows from the memory-mapped file
(`archparts.Qwen4PLEWeights.DiskShards`). So the estimate is about 76 GiB above what this load holds resident. The same
estimate would refuse the whole released model at any quant on a 62 GB machine, for the same table.

Not tried, because each is the maintainer's: loading with `GOINFER_NO_FIT_GUARD=1` (a bypass flag), and changing the
estimate (a guard's figure). The slice, the venv and the golden are in place, so the check is one test run once the
maintainer has chosen.

## Result, after the estimate fix (2026-12-13 19:44-19:45 PST)

Francis's decision, relayed by the coordinator at 19:23 PST: fix the estimate, with no bypass run. PR #1750 prices a
PLE n-gram table the loader pages at no resident bytes, using the loader's own predicate (`wbuild.Qwen4NgramPaged`). The slice's
plan is now 16.55 GiB of weights plus 4.00 GiB of KV, against the same 38.48 GiB budget. This run is from a local merge
of that branch into this one (`80da07dd6` merged as `22db1085c`), before #1750 reached `main`. The test binary was built with
`go test -c -tags realckpt` and run from `decoder/` under the shared timing lock, with `GOINFER_HEAVY_TESTS=1`;
[`sample_mem.sh`](sample_mem.sh) read the process's own `/proc/<pid>/status` every 0.2 s until it exited.

| | |
|---|---|
| `TestQwen4Slice_realWeightOracle` | **PASS**, 82.8 s ([`logs/gotest-after-fix.log`](logs/gotest-after-fix.log)) |
| last-logit cosine against transformers 5.27.1 f32 | 1.00000000 |
| argmax | 68626 = 68626 |
| greedy continuation, 8 tokens, each step recomputed | all 8 equal |
| the process's VmHWM | 25,785,736 kB (24.6 GiB) |
| the process's peak VmSwap | 4,664 kB |
| system swap in use, start → end (context only) | 1,769,912 → 2,387,300 kB |

Notes:

- VmHWM is above the 20.55 GiB plan. The resident count includes the file-backed pages the load touched while reading the
  mapped bf16 tensors into float32. The plan prices what the load keeps after reading.
- The process swapped 4.6 MB at its peak, under the 512 MB per-process guard. The photo server was running and busy the
  whole time, catching up after the PT17 stop and restart; the load average was 18.5 at the start. System swap grew
  603 MB in the same 84 s, and this run does not own it.
- Coverage: the test asserts the layer pattern (3 Gated DeltaNet, then 1 QSA with its indexer), the PLE on layer 1
  only, its 128 blocks paged from disk, 256 experts top-8, and 4 streams. QSA's block selection is not exercised,
  because the 21-token prompt is under `indexer_budget`.
- The checkpoint directory `decoder/testdata/qwen4-moe-slice` is an untracked symlink to `~/models/qwen4-35b-a3b-slice4`.
  Without it the test skips.
