# Live tool-renderer coverage probe (2026-12-27)

Follow-up to [`tool-call-coverage.md`](../tool-call-coverage.md) (findings 6 and 7: *"How often each model writes a usable call is not measured"*) and [`tool-union-2026-09-24.md`](tool-union-2026-09-24.md). Harness: `cmd/repotool/tool_call_probe.go:runToolCallProbe` (`repotool tool-call-probe`).

## Pre-registration (written and committed BEFORE any live cell run)

**Questions.**
1. **Constraint integrity (`schema_invalid`).** Across goinfer's constrained tool renderers (`gemma4`, `harmony`, `qwen4`, `mellum2`, modern `chatml` families, and `llama3`), does every parsed call emitted under `tool_choice: "required"` — and every armed call under `tool_choice: "auto"` — name a supplied tool with arguments valid against its JSON Schema (`required`, `additionalProperties: false`, string/integer/boolean types, and string `enum`)?
2. **Usable call rate & abstention (`valid_on_target`, `abstain_ok`).** At deterministic greedy decoding (`temperature: 0`, `max_tokens: 512`), how often does each live checkpoint emit an on-target tool call on 18 single-turn coding-agent tasks (`grep`, `glob`, `read`, `write_note`) under `auto` and `required`, and abstain on 2 explicit `NoTool` prompts (`abstain_ok / 2`)?
3. **Parsed-only & low-bit baseline (`inkling2`, `muse_glimmer`).** On parsed-only `post-check` renderers (`Inkling 2` at `Q8_0` vs 2-bit `UD-Q2_K_XL`, and `Muse Glimmer 1.5` 30B `INT4-Q4_K`), what fraction of `auto` and `required` turns produce schema-valid calls vs `schema_invalid`, `unwrapped_in_text`, `prose_abstained`, or post-check HTTP errors?

**Instrument & tier.** Tier 1 live checkpoint screen by day on an RTX 2070 SUPER, 8 GB (driver 620.85.02, 16-thread Ryzen 7 3700X, 64 GB RAM), checkpoints read exclusively from local NVMe (`--direct-load` or existing `.giw` sidecars so no new sidecars are written), `-ctx 4096`, exclusive timing lock (`repotool timing-lock run`). Fixed `N = 38` greedy requests per admitted cell (`20` `auto` = `18` tool + `2` `NoTool`; `18` `required`), content-keyed by `cell_key` (`cmd/repotool/tool_call_probe.go:toolProbeCellKey`). `-fit-only` runs first on every candidate cell; a cell refused by the fit guard is recorded as `refused` and not timed. Expected wall time: `-fit-only` ~2 min; live probe ~12–20 min across 11–13 cells (~30–90 s per cell).

**Registered cells (all local NVMe).**
- Constrained renderers (`forced_tool_call: "grammar"`):
  - `gemma4`: Gemma-4-E2B `Q4_0` (`gemma4-e2b-q40`), Gemma-4-E4B `Q4_0` (`gemma4-e4b-q40`), Gemma-4-12B `Q4_0` (`gemma4-12b-q40`, fit-checked on 8 GB).
  - `harmony`: `gpt-oss-20b` `MXFP4` (`gpt-oss-20b-mxfp4`, `-moe-cache-experts`).
  - `qwen4`: `Qwen4-35B-A3B` `Q4_K_M` (`qwen4-35b-a3b-q4km`, `-moe-cache-experts -thinking off`, fit-checked on 64 GB host / 8 GB VRAM).
  - `mellum2`: `Mellum2.1-12B-A2.5B-Instruct` `Q4_K_M` (`mellum2.1-12b-a2.5b-q4km`, `-moe-cache-experts -thinking off`).
  - `chatml`: `Qwen3-8B` `int4` (`qwen3-8b-int4`, `-thinking off`), `Qwen3.5-9B` `Q4_K_M` (`qwen3.5-9b-q4km`, `-thinking off`), `Qwen3.6-35B-A3B` `int4` (`qwen3.6-35b-a3b-int4`, `-moe-cache-experts -thinking off` — unrun in T0), `Granite-4.2-3B` `int4` (`granite-4.2-3b-int4`), `Nemotron-3-Nano-30B-A3B` `int4` (`nemotron-3-nano-30b-a3b-int4`, `-moe-cache-experts`).
  - `llama3`: `Llama-3.2-1B-Instruct` `Q4_K_M` (`llama-3.2-1b-q4km`).
- Parsed-only renderers (`forced_tool_call: "post-check"`):
  - `inkling2`: `Inkling-2-Mini` `Q8_0` (`inkling2-mini-q8`) and `Inkling-2-Mini` `UD-Q2_K_XL` (`inkling2-mini-ud-q2kxl`).
  - `muse_glimmer`: `Muse-Glimmer-1.5-30B` `INT4-Q4_K` (`muse-glimmer-1.5-30b-int4`).

**Decision & grading rules.**
- **Hard grammar gate (constrained cells):** On every cell reporting `forced_tool_call: "grammar"`, `required.schema_invalid` MUST equal **0** (and on opener-constrained `auto` families — all except `llama3` prose-then-JSON — `auto.schema_invalid` MUST equal **0**, excluding `finish_reason == "length"` truncations). Any `schema_invalid > 0` on an armed constrained call is a grammar/parser defect to file and fix, not a model score.
- **Usability bands (descriptive, for `docs/tool-call-coverage.md`):** Per cell we report `auto` attempted (`attempted/18`), `auto` schema-valid (`schema_valid/attempted`), `auto` usable on-target (`valid_on_target/18`), `auto` abstention (`abstain_ok/2`), and `required` schema-valid / on-target (`schema_valid/18`, `valid_on_target/18`). A cell started with 1-minute loadavg `> 8.0` is `void` and re-run.
- **Not claimed.** Single-turn `T=0` rates over 20 prompts screen live renderer + grammar + model call-initiation behavior; multi-turn editing reliability belongs to downstream agent evaluations.

## Results

Run on an RTX 2070 SUPER, 8 GB (driver 620.85.02, 16-thread Ryzen 7 3700X, 64 GB RAM), build `9fd565140`, all checkpoints read from local NVMe under exclusive timing lock (`08:46–10:08 PST`; 14 CUDA cells completed in 37 min, and the sole CPU 30B cell `muse-glimmer-1.5-30b-int4` took 44 min). Every cell started well inside the heavy-load gate (`loadavg_1m` `1.49–5.01` vs `8.0` ceiling; `60.3–61.3 GB` `MemAvailable`; `7,204 MiB` free VRAM). Re-running `repotool tool-call-probe -resume` reused all 15 cells by `cell_key` in `< 0.3 s`. Per-cell JSON records: [`tool-renderer-live-2026-12-27/summary.jsonl`](tool-renderer-live-2026-12-27/summary.jsonl).

| cell | family | renderer | `forced_tool_call` | decode path (weights) | `auto` attempted | `auto` schema-valid | `auto` on-target | `auto` unwrapped / prose / trunc | `auto` abstain | `required` schema-valid (`on-target`) | `required` invalid / err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `gemma4-e2b-q40` | Gemma 4 | `gemma4` | `grammar` | `cuda-resident (int4)` (`2.59 GiB`) | 18/18 | **18/18** | **18/18** | 0 / 0 / 0 | 2/2 | **18/18** (18/18) | **0** / 0 |
| `gemma4-e4b-q40` | Gemma 4 | `gemma4` | `grammar` | `cuda-resident (int4)` (`4.19 GiB`) | 18/18 | **18/18** | **18/18** | 0 / 0 / 0 | 2/2 | **18/18** (18/18) | **0** / 0 |
| `gemma4-12b-q40` | Gemma 4 | `gemma4` | — | refused on 8 GB VRAM (`6.65 GiB` dense weights + `305 MB` reserve > `6.93 GiB` free) | — | — | — | — | — | — | — |
| `gpt-oss-20b-mxfp4` | gpt-oss | `harmony` | `grammar` | `cuda-resident (int4)` (`11.46 GiB`, streamed experts) | 18/18 | **18/18** | **16/18** | 0 / 0 / 0 | 2/2 | **18/18** (16/18) | **0** / 0 |
| `qwen4-35b-a3b-q4km` | Qwen4-MoE | `qwen4` | `post-check` | `cuda-resident (int4)` (`18.86 GiB`, streamed experts) | 18/18 | **18/18** | **17/18** | 0 / 0 / 0 | 2/2 | **18/18** (17/18) | **0** / 0 |
| `mellum2.1-12b-a2.5b-q4km` | Mellum2 | `mellum2` | `grammar` | `cuda-resident (int4)` (`6.56 GiB`, streamed experts) | 18/18 | **18/18** | **17/18** | 0 / 0 / 0 | 2/2 | **18/18** (17/18) | **0** / 0 |
| `qwen3-8b-int4` | Qwen3 | `chatml` | `grammar` | `cuda-resident (int4)` (`4.80 GiB`) | 18/18 | **18/18** | **18/18** | 0 / 0 / 0 | 2/2 | **18/18** (18/18) | **0** / 0 |
| `qwen3.5-9b-q4km` | Qwen3.5 | `chatml` | `grammar` | `cuda-resident (int4)` (`5.54 GiB`) | 18/18 | **18/18** | **15/18** | 0 / 0 / 0 | 2/2 | **18/18** (15/18) | **0** / 0 |
| `qwen3.6-35b-a3b-int4` | Qwen3.5-MoE | `chatml` | `grammar` | `cuda-resident (int4)` (`18.66 GiB`, streamed experts) | 17/18 | **17/17** | **17/18** | 0 / 0 / 1 | 2/2 | **18/18** (18/18) | **0** / 0 |
| `granite-4.2-3b-int4` | Granite 4.2 | `chatml` | `grammar` | `cuda-resident (int4)` (`2.13 GiB`) | 3/18 | **3/3** | **2/18** | 0 / 11 / 4 | 2/2 | **18/18** (17/18) | **0** / 0 |
| `nemotron-3-nano-30b-a3b-int4` | Nemotron-H | `chatml` | `grammar` | `cuda-resident (int4)` (`17.22 GiB`, streamed experts) | 18/18 | **18/18** | **18/18** | 0 / 0 / 0 | 0/2 | **18/18** (18/18) | **0** / 0 |
| `llama-3.2-1b-q4km` | Llama 3.x | `llama3` | `grammar` | `cuda-resident (int4)` (`0.76 GiB`) | 0/18 | **0/0** | **0/18** | 16 / 0 / 2 | 1/2 | **18/18** (15/18) | **0** / 0 |
| `inkling2-mini-q8` | Inkling 2 | `inkling2` | `post-check` | `cuda-resident (int4)` (`14.15 GiB`, streamed experts) | 18/18 | **18/18** | **17/18** | 0 / 0 / 0 | 2/2 | **18/18** (17/18) | **0** / 0 |
| `inkling2-mini-ud-q2kxl` | Inkling 2 | `inkling2` | `post-check` | `cuda-resident (int4)` (`1.34 GiB` dense + native 2-bit experts) | 18/18 | **18/18** | **16/18** | 0 / 0 / 0 | 2/2 | **18/18** (16/18) | **0** / 0 |
| `muse-glimmer-1.5-30b-int4` | Muse Glimmer 1.5 | `muse_glimmer` | `post-check` | `cpu (int4)` (`15.69 GiB`) | 18/18 | **18/18** | **17/18** | 0 / 0 / 0 | 2/2 | **18/18** (17/18) | **0** / 0 |

### Verdict and findings

1. **Hard grammar gate — PASS (`0` `schema_invalid` across all 10 constrained cells).** Across all 10 measured `forced_tool_call: "grammar"` cells, `required` produced **180 / 180 (100%)** schema-valid calls (`0` invented tool names, `0` malformed bodies, `0` missing required keys, `0` type or `enum` violations), and `auto` produced **145 / 145 (100%)** schema-valid calls among all attempted calls.
2. **`qwen4` defaults to its template's XML tool form (`post-check`), not Hermes JSON.** Serving `Qwen4-35B-A3B` live printed `[chat: qwen4, thinking: template default on, serving off, tools: the model's own template form (-tool-format hermes for goinfer's)]` (`chat/qwen4.go:Qwen4`), reporting `forced_tool_call: "post-check"`. Under that default XML form it still emitted `18/18` schema-valid calls (`17/18` on-target) under both `auto` and `required` and `2/2` abstention; `--tool-format hermes` switches `qwen4` to Hermes `<tool_call>{…}</tool_call>` JSON with `grammar` enforcement. [`tool-call-coverage.md`](../tool-call-coverage.md) is updated to separate `qwen4`'s default from `chatml`/`mellum2`.
3. **Previously unmeasured constrained renderers (`gemma4`, `harmony`, `mellum2`) and `Qwen3.6-35B-A3B` (unrun in T0).**
   - `gemma4` (`E2B` and `E4B` `Q4_0`, using Gemma 4's native `<|tool_call>call:NAME{…}<tool_call|>` grammar): `18/18` on-target under `auto`, `2/2` abstention, and `18/18` on-target under `required`.
   - `harmony` (`gpt-oss-20b` `MXFP4`, `max_tokens: 1024` so `auto`'s analysis channel completes before `to=functions.NAME`): `18/18` schema-valid (`16/18` on-target) under both `auto` and `required`, `2/2` abstention.
   - `mellum2` (`Mellum2.1-12B-A2.5B` `Q4_K_M`): `18/18` schema-valid (`17/18` on-target) under both `auto` and `required`, `2/2` abstention.
   - `Qwen3.6-35B-A3B` (`chatml`, unrun in T0 when host baseline swap tripped the swap guard): with `-ctx 4096` and `-moe-cache-experts` (`18.66 GiB` weights), `17/18` on-target under `auto` (`1` length stop at 512 tokens), `2/2` abstention, and `18/18` on-target under `required`.
4. **Call-initiation failure modes under `auto` that `required` removes (`Granite 4.2`, `Llama 3.2 1B`) vs over-calling (`Nemotron 3 Nano`).**
   - `Granite-4.2-3B` (`chatml`) rarely initiates a multi-tool call under `auto` (`3/18` attempted, `11` prose replies, `4` length stops), yet under `required` scores **18/18 schema-valid (`17/18` on-target)**.
   - `Llama-3.2-1B` (`llama3`), when given a system prompt under `auto`, wrote prose before JSON or non-`{"name": "` key ordering on `16/18` tool turns (`unwrapped_in_text`), so start-anchored `llama3` arming did not fire (`0/18` parsed); under `required` (constrained from token 1) it scored **18/18 schema-valid (`15/18` on-target)**.
   - `Nemotron-3-Nano-30B-A3B` (`chatml`) scored `18/18` on-target under both `auto` and `required`, but called tools on both `NoTool` prompts under `auto` (`0/2` abstention).
5. **Parsed-only renderers (`inkling2`, `muse_glimmer`) and `Q8_0` vs 2-bit `UD-Q2_K_XL`.**
   - `Inkling-2-Mini` `Q8_0` (`14.15 GiB` weights) scored `18/18` schema-valid (`17/18` on-target, `2/2` abstention) on both `auto` and `required`; 2-bit `UD-Q2_K_XL` (`1.34 GiB` resident dense + native 2-bit experts via `--native-experts`, `6×` faster load) kept `18/18` schema-valid and `2/2` abstention, losing 1 on-target call (`17/18 -> 16/18`).
   - `Muse-Glimmer-1.5-30B` `INT4-Q4_K` (`muse_glimmer` ATEM channel) scored `18/18` schema-valid (`17/18` on-target, `2/2` abstention) under both `auto` and `required`.
