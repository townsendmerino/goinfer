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

*(Pending live run — populated after execution.)*
