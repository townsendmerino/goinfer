# PT4: released weights against `transformers` for Olmicro, LFM3 and Aion 1.0 Instruct (2026-12-12)

The check goinfer #1665 introduced and #1725 last used: goinfer's CPU forward pass at f32 against Hugging Face
`transformers` at float32 on the released weights, per position, for the worst logit cosine and next-token agreement.
Not a speed measurement and not a comparison of two goinfer backends.

**Result.** Olmicro and LFM3 match and their parity records move to `validated` / `full-forward-oracle`. Aion 1.0
Instruct was not run: neither side fits the machine used at f32. It stays `experimental` / `tiny-golden`.

| family | checkpoint (repository commit) | transformers | prompt | worst cosine | mean cosine | next token |
|---|---|---|---|---|---|---|
| `olmicro` | `allenai/olmicro-275m-base` (`04437a6c`) | 5.15.0 and 5.16.1 | 11 tokens | 1.000000 (1−cos 1.1e-13) | 1.000000 | 11 of 11 |
| `olmicro` | same | 5.15.0 and 5.16.1 | 412 tokens | 1.000000 (1−cos 3.8e-12) | 1.000000 | 412 of 412 |
| `lfm3` | `LiquidAI/LFM3-1.7B` (`f382538c`) | 5.16.1, see below | 11 tokens | 1.000000 (1−cos 1.1e-11) | 1.000000 | 11 of 11 |
| `lfm3` | same | 5.16.1, see below | 423 tokens | 1.000000 (1−cos 2.7e-11) | 1.000000 | 423 of 423 |
| `aion_instruct` | `microsoft/Aion-1.0-Instruct-2.3B` (`c29e95f3`) | not run | | | | |

Largest absolute logit difference: 1.5e-05 and 2.6e-05 (Olmicro), 5.4e-05 and 7.3e-05 (LFM3). Per layer against
`output_hidden_states`, every residual agrees to a relative difference under 2.2e-06 (the last entry of
`hidden_states` is taken after the final norm in both model codes, so it is not comparable with a residual and is not
counted). The 423-token prompt is longer than LFM3's 256-token sliding window, so the window is exercised; Olmicro has no
window.

## Setup

- Machine: an Intel i5-8257U laptop, 16 GB, CPU only (linux/amd64), go 1.27.2 (fetched by `go` for the `go.mod`
  toolchain line), goinfer at `a455010d4`.
- goinfer side: `decoder.Load` with `Backend: "cpu"`, `Quant: ""` (f32) and `KVQuant: "f32"`, one `ForwardCapture` per
  token, logits and every layer's residual written as float32 (`pt4_dump_test.go.txt`; it was copied into `decoder/` for
  the run and is not part of the tree).
- Reference side: Python 3.14.4, torch 2.15.0+cpu, `AutoModelForCausalLM.from_pretrained(dir, dtype=torch.float32,
  trust_remote_code=True)`, eval mode, one forward over the whole prompt with `output_hidden_states=True`
  (`hf_oracle.py`). The model code is each repository's own, from the commit above. Every floating-point buffer of the
  loaded module was checked finite (the RoPE tables of LFM3; Olmicro registers none).
- Checkpoints downloaded from Hugging Face at the commits above to local disk and read from there; each weight file's
  sha256 equals the repository's (`bb773068…ff9d` Olmicro, `135922ca…4330` LFM3, `6c779881…984e` Aion).
- Prompts: `prompt-short.txt` and `prompt-long.txt`, tokenized by each repository's tokenizer with its defaults.
- Comparison in float64: cosine per position over the vocabulary, argmax equality per position.

## LFM3: no transformers release checked runs the repository's model code as published

`LiquidAI/LFM3-1.7B`'s `modeling_lfm3.py` (unchanged since the repository's first commit) could not be run unmodified by
any of the eight transformers releases checked, 5.12.1 to 5.16.1 (5.12.0 and 5.16.0 were not looked at):

- 5.15.0 and 5.16.1 (run), and 5.15.1 (by its source), rewrite a custom-code config's legacy layer-type names after the config's own validation
  (`PreTrainedConfig.validate_layer_type`: `conv` becomes `linear_attention`). The model code builds its masks by the
  released names and fails with `KeyError: 'linear_attention'`.
- 5.12.1 (run), and 5.13.0 to 5.14.1 (by their source), do not rewrite `conv` but lack `use_kernel_func_from_hub_with_fallback`, which the model code imports.

The reference above was therefore run under 5.16.1 with the released `layer_types` put back on the loaded config before
the model is built (`hf_oracle.py`, the `RESTORING` line). The model code and the weights are untouched, and the script
asserts the model's config carries the released list. This is a deviation from "the repository's code as it loads", and
it is the reason this section exists. The tiny golden was not affected: a config built directly, not loaded as custom
code, is not rewritten.

## Aion 1.0 Instruct: not run on this machine

- goinfer: `goinfer-chat fit -quant f32 -ctx 512 -backend cpu` says `NOT PLANNED @ f32`: 8.53 GiB resident + 0.36 GiB KV
  = 8.88 GiB against a budget of 7.39 GiB (70% of the 10.56 GiB available).
- transformers at float32 holds 2,288,831,488 parameters × 4 bytes = 8.53 GiB of weights alone, over the same budget.
- `fit -quant bf16` plans goinfer's side at 4.26 GiB + 0.36 GiB, but the float32 reference still does not fit, and a
  bf16 reference would be a different check from the one above.

It needs a machine with about 12 GiB available for one process. The checkpoint's sha256 is above.

## What the fit plan did not show

goinfer's f32 load of LFM3 was planned at 6.46 GiB and its process peaked at 9.1 GB resident (`VmHWM`-equivalent,
sampled each second; no swap used by the process, lowest `MemAvailable` 4.9 GB). The checkpoint is bf16 on disk, 3.46 GB,
and is mapped while it is widened; mapped file pages count as resident. Not investigated further here.

## The other tiny-only families: which released checkpoint would fit this machine (listed, not run)

From the public Hugging Face API on 2026-12-12 (smallest released checkpoint of each family's `model_type`; parameter
counts and safetensors sizes as the API reports them). "f32" is parameters × 4 bytes, arithmetic only, against the same
7.3 GiB budget; the tool's own plan decides before any run.

| family | smallest released checkpoint | parameters | on disk | f32 | fits by arithmetic |
|---|---|---|---|---|---|
| `gpt_bigcode` | bigcode/tiny_starcoder_py | 0.164B | 0.66 GB (f32) | 0.61 GiB | yes |
| `glm_ocr` | zai-org/GLM-OCR | 1.325B with the vision tower | 2.65 GB | 4.94 GiB | yes (text and vision) |
| `llama-nsa` | zen-E/NSA-1B | 1.476B | 2.95 GB | 5.50 GiB | yes |
| `glm` | zai-org/glm-edge-1.5b-chat | 1.593B | 3.19 GB | 5.94 GiB | yes |
| `qwen` | Qwen/Qwen-1_8B (custom code) | 1.837B | 3.67 GB | 6.84 GiB | yes, 0.46 GiB under the budget |
| `helium` | kyutai/helium-1-preview-2b | 2.173B | 4.35 GB | 8.09 GiB | no |
| `aion_instruct` | microsoft/Aion-1.0-Instruct-2.3B | 2.289B | 4.58 GB | 8.53 GiB | no (planned, above) |
| `olmoe` | allenai/OLMoE-1B-7B-0924 | 6.92B | 13.8 GB | 25.8 GiB | no |
| `llama4_text` | meta-llama/Llama-Guard-4-12B (gated) | 12.0B with the vision tower | 24.0 GB | 44.7 GiB | no |
| `inkling2_loop` | thinkingmachines/Inkling-2-Mini-Base (released quantized) | 26.4B elements | 19.5 GB | | no |
| `qwen3_vl_moe` | Qwen/Qwen3-VL-30B-A3B-Instruct | 31.1B | 62.1 GB | 116 GiB | no |
| `seed_oss` | ByteDance-Seed/Seed-OSS-36B-Instruct | 36.2B | 72.3 GB | 135 GiB | no |
| `flint` | RecursiveSI/flint | 39.8B | 79.6 GB | 148 GiB | no |
| `mixtral` | mistralai/Mixtral-8x7B-v0.1 | 46.7B | 93.4 GB | 174 GiB | no |
| `qwen4_moe` | Qwen/Qwen4-35B-A3B | 56.8B as counted | 114 GB | 212 GiB | no |
| `hunyuan_v1_moe` | tencent/Hunyuan-A13B-Instruct | 80.4B | 161 GB | 299 GiB | no |
| `glm4_moe` | zai-org/GLM-4.5-Air | 110B | 221 GB | 412 GiB | no |
| `dots1` | dots-studio/dots.llm1.base | 143B | 286 GB | 532 GiB | no |

Not settled by the listing: whether the kyutai repository published as `llama` (helium-1-2b, 2.02B, 7.54 GiB at f32)
counts for `helium`; whether Llama-Guard-4's text stack is what `llama4_text` runs; and a second `dots.llm1.base`
repository under another owner that reports 1.54B parameters with the full model's config, which looks truncated.
