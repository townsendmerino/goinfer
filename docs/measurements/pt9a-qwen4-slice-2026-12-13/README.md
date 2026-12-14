# PT9a: the Qwen4-35B-A3B four-layer slice check against the released weights (2026-12-13, nobara)

**Status: STOPPED at goinfer's load, waiting on the maintainer.** The slice was cut and the Hugging Face reference
ran. goinfer's fit guard refused to load the slice before its first forward (below), so nothing has been compared.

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
