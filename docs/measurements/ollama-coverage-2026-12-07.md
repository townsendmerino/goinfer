# Ollama library coverage snapshot — which of Ollama's 60 most-pulled models goinfer runs (2026-12-07)

A snapshot, not a benchmark. It answers one question for someone arriving from Ollama: does goinfer run the
model I already use? It replaces [the 2026-10-09 snapshot](ollama-coverage-2026-10-09.md) as the source
for the "Coming from Ollama?" section of the site's Models page, after `olmo2` was added to `docs/capability-matrix.json`.

## Method

- **Source.** `https://ollama.com/library?sort=popular`, read 2026-12-07 at 16:43 PST. The raw page is kept
  beside this file (`ollama-coverage-2026-12-07/library.html.gz`) with the script that reads it (`parse.py`):
  the first 60 entries, in page order, with the pull count and capability tags the page prints. Compared to
  2026-10-09, three tags entered the top 60 (`devstral-small-2`, `smollm`, `sqlcoder`) and three dropped out
  (`minimax-m2.7`, `llava-llama3`, `qwq`).
- **Pull counts are cumulative since each model was published.** Pull counts are as printed.
- **Capability tags.** The `cloud` chip (a hosted variant, not a model capability) is left out.
- **What changed since 2026-10-09.** `olmo2` moves from N to S now that `olmo2` is in `docs/capability-matrix.json`
  (safetensors only). Among the three newly-entered tags, `devstral-small-2` (`mistral3`) and `smollm` (`llama`)
  are S, and `sqlcoder` (`gpt_bigcode`) is N.

## Result

| status | tags | pulls (M) | share of the 60's pulls |
|---|---|---|---|
| S, supported | 51 | 968.7 | 95.1% |
| T, text only (Ollama ships vision) | 0 | 0.0 | 0.0% |
| N, not supported | 8 | 46.8 | 4.6% |
| U, unverified | 1 | 3.1 | 0.3% |
| **all 60** | **60** | **1018.6** | **100%** |

**The sentence the site may use:** "Of the 60 most-pulled models in Ollama's library on 2026-12-07, goinfer runs the families behind 95.1% of the pulls as Ollama ships them; 0.0% run as text only."

## The 60, in page order

| # | Ollama tag | pulls (M) | Ollama tags | goinfer family | status | needs | note |
|---|---|---|---|---|---|---|---|
| 1 | llama3.1 | 121.7 | tools | llama | S |  |  |
| 2 | nomic-embed-text | 100.4 | embedding | encoder:nomic-bert | S |  |  |
| 3 | deepseek-r1 | 95.8 | tools, thinking | qwen2 / qwen3 / llama / deepseek_v3 | S |  | distills plus the 671B |
| 4 | llama3.2 | 89.2 | tools | llama | S |  |  |
| 5 | qwen2.5 | 49.1 | tools | qwen2 | S |  |  |
| 6 | qwen3 | 46.1 | tools, thinking | qwen3 | S |  |  |
| 7 | gemma3 | 42.5 | vision | gemma3 | S |  |  |
| 8 | gemma2 | 38.3 |  | gemma2 | S |  |  |
| 9 | mistral | 34.4 | tools | mistral | S |  |  |
| 10 | gemma4 | 30.7 | vision, tools, thinking, audio | gemma4 | S |  | images yes; audio input not yet |
| 11 | qwen3.5 | 28.8 | vision, tools, thinking | qwen3_5 / qwen3_5_moe | S |  | images from safetensors, dense sizes only; Ollama's GGUF and the MoE sizes run as text |
| 12 | llama3 | 26.1 |  | llama | S |  |  |
| 13 | qwen2.5-coder | 24.9 | tools | qwen2 | S |  |  |
| 14 | phi3 | 18.5 |  | phi3 | S |  |  |
| 15 | mxbai-embed-large | 17.8 | embedding | encoder:bert | S |  |  |
| 16 | gpt-oss | 16.3 | tools, thinking | gpt-oss | S |  |  |
| 17 | llava | 15.5 | vision | — | N | llava_next |  |
| 18 | qwen3-coder | 11.7 | tools | qwen3_moe | S |  |  |
| 19 | glm-ocr | 9.6 | vision, tools | glm_ocr | S |  | images from the safetensors checkpoint only (no GGUF); the vision tower runs on the CPU; tool calls are not rendered; parity tier experimental |
| 20 | bge-m3 | 9.3 | embedding | encoder:xlm-roberta | S |  |  |
| 21 | codellama | 8.7 |  | llama | S |  |  |
| 22 | qwen3.8 | 8.6 | vision, tools, thinking | qwen3_5 / qwen3_5_moe | S |  | images from safetensors, dense sizes only; Ollama's GGUF and the MoE sizes run as text |
| 23 | gemma | 8.5 |  | gemma | S |  | Gemma 1 |
| 24 | qwen | 8.5 |  | — | N | qwen | Qwen 1 |
| 25 | qwen3.6 | 8.1 | vision, tools, thinking | qwen3_5 / qwen3_5_moe | S |  | images from safetensors, dense sizes only; Ollama's GGUF and the MoE sizes run as text |
| 26 | phi4 | 7.9 |  | phi3 | S |  | Phi-4 uses the phi3 architecture |
| 27 | qwen3-vl | 7.8 | vision, tools, thinking | qwen3_vl | S |  | images from the safetensors checkpoint only (no GGUF); verified on Qwen3-VL-2B |
| 28 | llama2 | 7.7 |  | llama | S |  |  |
| 29 | tinyllama | 7.0 |  | llama | S |  |  |
| 30 | qwen2.5vl | 6.9 | vision | qwen2_5_vl | S |  | safetensors only |
| 31 | qwen2 | 6.4 | tools | qwen2 | S |  |  |
| 32 | minicpm-v | 5.8 | vision | — | N | minicpmv |  |
| 33 | mistral-nemo | 5.8 | tools | mistral | S |  |  |
| 34 | llama3.2-vision | 5.7 | vision | — | N | mllama | cross-attention (mllama) |
| 35 | qwen3-embedding | 5.0 | embedding | qwen3 | S |  |  |
| 36 | deepseek-coder | 5.0 |  | llama | S |  |  |
| 37 | llama3.3 | 4.5 | tools | llama | S |  |  |
| 38 | dolphin3 | 4.3 |  | llama | S |  |  |
| 39 | smollm2 | 4.3 | tools | llama | S |  |  |
| 40 | all-minilm | 4.1 | embedding | encoder:minilm | S |  |  |
| 41 | deepseek-v3 | 3.9 |  | deepseek_v3 | S |  |  |
| 42 | olmo2 | 3.8 |  | olmo2 | S |  | safetensors only |
| 43 | deepseek-coder-v2 | 3.5 |  | deepseek_v2 | S |  |  |
| 44 | codegemma | 3.4 |  | gemma | S |  | the Gemma 1 architecture |
| 45 | snowflake-arctic-embed | 3.3 | embedding | encoder:arctic | S |  |  |
| 46 | orca-mini | 3.2 |  | llama | S |  |  |
| 47 | mistral-small | 3.2 | tools | mistral | S |  |  |
| 48 | starcoder2 | 3.1 |  | — | N | starcoder2 |  |
| 49 | granite3.1-moe | 3.1 | tools | — | N | granitemoe | granitemoe; goinfer has granite and granitemoehybrid |
| 50 | nemotron-3-super | 3.1 | tools, thinking | nemotron_h | U |  | family matches; the Super MoE variant is unchecked |
| 51 | embeddinggemma | 3.1 | embedding | gemma3 | S |  |  |
| 52 | translategemma | 3.0 | vision | gemma3 | S |  |  |
| 53 | mixtral | 3.0 | tools | mixtral | S |  | parity tier experimental |
| 54 | devstral-small-2 | 2.9 | vision, tools | mistral3 | S |  | images from the safetensors checkpoint only (no GGUF); vision tower runs on CPU float32 |
| 55 | llama2-uncensored | 2.8 |  | llama | S |  |  |
| 56 | falcon3 | 2.7 |  | llama | S |  |  |
| 57 | gemma3n | 2.6 | vision | — | N | gemma3n |  |
| 58 | mistral-small3.2 | 2.6 | vision, tools | mistral3 | S |  | the Pixtral tower is verified on Ministral 3 3B (same architecture); safetensors only |
| 59 | smollm | 2.5 |  | llama | S |  |  |
| 60 | sqlcoder | 2.5 |  | — | N | gpt_bigcode | StarCoder (gpt_bigcode) |
