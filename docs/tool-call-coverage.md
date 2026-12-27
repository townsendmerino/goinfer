# Tool-call coverage by family

Which families get **constrained** tool calls (a call cannot be malformed or name a tool you did not supply), which get tool calls
**parsed only**, and which get **none** — and on what evidence. Task T4 of
[`task-tool-grammar-union-2026-09.md`](tasks/task-tool-grammar-union-2026-09.md). The capability matrix's families are the rows;
"tools: yes" there (or anywhere) does not imply constrainability — this page is where that is decided.

## How a family gets its tool behaviour

goinfer does not assign a chat template per family. It fingerprints the **checkpoint's own template** (`chat.Detect`, `chat/chat.go`)
into one of its renderers, and the renderer decides tools:

| renderer | tools | call form | `required` / named | `auto` |
|---|---|---|---|---|
| chatml, mellum2 | yes | `<tool_call>{…}</tool_call>` | constrained from token 1 | constrained from the opener |
| qwen4 | yes | `<tool_call><function=NAME><parameter=KEY>…</parameter></function></tool_call>` by default (`--tool-format hermes`: `<tool_call>{…}</tool_call>`) | default: unconstrained, checked after generation (`--tool-format hermes`: constrained from token 1) | default: parsed only (`--tool-format hermes`: constrained from the opener) |
| mistral (v0.3) | yes | `[TOOL_CALLS] [{…}]` | constrained from token 1 | constrained from the opener |
| llama3 | yes | bare `{…}` | constrained from token 1 | constrained when the reply begins `{"name": "`; a call after prose is parsed only |
| llama4 (Llama 4, the first release's template) | yes | bare `{"name", "parameters"}`, after optional `<\|python_start\|>` / `<\|python_end\|>` markers | constrained from token 1 | as llama3 |
| gemma4 | yes | `<\|tool_call>call:NAME{key:value,…}<tool_call\|>`, strings between `<\|"\|>` markers | constrained from token 1 (name and arguments schema) | constrained from `<\|tool_call>` |
| harmony (gpt-oss) | yes | a Harmony message to `functions.NAME` with a JSON body | constrained from token 1 (name and arguments schema), with no analysis message before the call | constrained from `to=functions.` in a message header |
| deepseek_v3 (DeepSeek-V2.5, V3) | yes; the template writes no tool list, so the tools go in the system prompt | `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME` then the arguments fenced as JSON | constrained from token 1 (name and arguments schema) | constrained from `<｜tool▁call▁begin｜>` |
| ministral (Ministral 3) | yes, when the template writes `[ARGS]` and no `[CALL_ID]` | `[TOOL_CALLS]NAME[ARGS]{…}` | constrained from token 1 (name and arguments schema) | constrained from `[TOOL_CALLS]` |
| phi4_mini (Phi-4-mini) | yes; the tools go in the system turn as `<\|tool\|>[…]<\|/tool\|>`, the model card's form | `<\|tool_call\|>[{…}]<\|/tool_call\|>` | constrained from token 1 | constrained from `<\|tool_call\|>` |
| glm45 (GLM-4.5), flint | yes | `<tool_call>NAME` with `<arg_key>` / `<arg_value>` pairs, string values unquoted | named: 400; `required` / `any`: unconstrained, and a reply with no call is an error | parsed only |
| muse_glimmer (Muse Glimmer 1.5) | yes | channel message to a tool with ATEM `<atem:function_calls>` parameters typed by the tool's schema | unconstrained; named and `required` / `any` checked after generation | parsed only (Muse Glimmer 1.0 uses Jinja, no tool parsing) |
| inkling2 (Inkling 2) | yes | Inkling 2 tool channel | unconstrained; checked after generation | parsed only |
| gemma3, phi3, phi3_orig, phi4 (phi-4 14B) | no: the released template defines no tool form | — | 400 on a named choice | — |
| none recognised (Jinja or raw) | no | — | checkpoint's Jinja template (`--chat-template`), else raw completion | — |

On chatml/mellum2 an unwrapped call that names a supplied tool is also accepted (Qwen2.5-Coder writes calls without the wrapper).
A ChatML model under `-tool-format template` takes its own XML form and is parsed only, as glm45 is: in both, a string argument
is bare text whose type the parser infers, so no grammar can promise the parsed value fits the schema. On gemma4, a tool whose
property names or string literals its form cannot write (a name with a colon, a value holding the marker) is not constrained: a
named choice is a 400 and `required` / `any` is checked after the reply. Each
model's `/v1/models` entry says how a forced call is enforced on it (`forced_tool_call`: `grammar`, `post-check` or `off`;
`docs/server.md`).
Under `auto`, a server running speculative decoding keeps its drafter while the reply is prose and switches to the grammar at the call's opener.

## Census, 2026-09-24

> **Superseded in two rows since the census (checked 2026-10-18 at main `0de92cd9`):** gpt-oss (harmony) now has tools, not none; Phi-3 is now recognised (`phi3`, `phi3_orig`), still without tools. The rows below
> keep the census's own reading, with the change noted.

**Method.** Every checkpoint on `nobara-pc` (`~/models` and the `/srv/models` archive; metadata read only) loaded through the same
tokenizer loaders `serve` uses, then `chat.Detect`, `SupportsTools` and `ToolCallWrapper` — the real code path, not a reading of names.
The driver was throwaway; its output is summarised here. A family's row describes **the checkpoints this box has**; where those are
pruned copies without their released template, the row says so instead of guessing.

| family | checkpoint(s) examined | resolves to | tool calls | caveat |
|---|---|---|---|---|
| Qwen2 / Qwen2.5 | qwen2.5-0.5b/7b-instruct, qwen2.5-coder-0.5b/1.5b (GGUF + safetensors) | chatml | **constrained** | measured (T0, T1–T3) |
| Qwen2-MoE | qwen15-moe-a27b | chatml | **constrained** | |
| Qwen2.5-VL | qwen25vl-3b-instruct | chatml | **constrained** | |
| Qwen3 | qwen3-1.7b (bf16, Q8_0), qwen3-4b, Qwen3-0.6B Q8_0 | chatml | **constrained** | |
| Qwen3-MoE | qwen3moe-30b-a3b-bf16 | chatml | **constrained** | |
| Qwen3-Next | qwen3next-80b-partial | chatml | **constrained** | |
| Qwen3.5-MoE | qwen3.6-35b-a3b (safetensors, Q8_0, Q4_K_M), Qwen3.5-35B-A3B Q4_K_M | chatml | **constrained** | |
| Qwen3.8 | qwen3.5-0.8b, qwen3.8-27b, Qwen3.8-27B GGUF | chatml | **constrained** | |
| Nemotron-H | Nemotron-3-Nano-30B (bf16, GGUF) | chatml | **constrained** | Nemotron-Nano-9B-v2 (HF and Q8_0): not recognised → none |
| Mellum2 | mellum2-unq | mellum2 | **constrained** | template is only in `chat_template.jinja`; resolved as generic chatml until finding 1 was fixed (same call form) |
| Llama (3.x) | llama-3.2-1b-instruct Q4_K_M | llama3 | **constrained** under `required`; under `auto` **when the reply begins as a call** | option (c), 2026-09-24: of the calls that armed, 0 invented names / broken bodies / invalid arguments; unusable calls 12/185 → 4/185 overall, the rest are prose-then-JSON or a non-`name`-first shape |
| Gemma 4 | E2B, 12B, 26B-A4B (HF and GGUF) | gemma4 | **parsed only** | bespoke call syntax, no JSON form. **Since then:** constrained (finding 7) |
| Gemma 3 | gemma-3-4b-it, gemma3-1b | gemma3 | none | template has no tool form in goinfer |
| gpt-oss | gpt-oss-20b (HF, MXFP4 GGUF), 120b partial | harmony | none | harmony had no tool support at the census. **Since then:** has tools, constrained (finding 7) |
| Granite 4.2 | granite-4.2-3b + the released template (`ibm-granite/granite-4.2-3b` @ `e459acceac`) | chatml | **constrained** | released template verified 2026-09-24: chatml turns, Hermes `<tool_call>` JSON — the form goinfer renders, parses and constrains |
| SmolLM3 | smollm3-3b + the released template (`HuggingFaceTB/SmolLM3-3B` @ `a07cc9a04f`) | none (declined) | none | the released template carries `## Metadata`; `chat.Detect` declines it on purpose (M-36). The local copy has no template and resolves to chatml by the vocab fallback — serve the released checkpoint, not a pruned one |
| Olmo 3 | olmo3-7b-think + the released templates (`allenai/Olmo-3-7B-Think` @ `d97e442d7c`, `allenai/Olmo-3-7B-Instruct` @ main) | none (declined) | none | both released templates use `<functions>`/`<function_calls>` XML; declined on purpose (M-36). Same pruned-local-copy caveat as SmolLM3 |
| LFM2.5 | lfm25-2.6b + the released template (`LiquidAI/LFM2.5-2.6B` @ `654f9463ce`) | chatml | **mismatched — not constrained in practice** | the released template has chatml turns but its tool calls are `<|tool_call_start|>[pythonic calls]<|tool_call_end|>`, not Hermes JSON. goinfer renders the tool list and parses/constrains calls in the Hermes form, so the model's real calls are neither parsed nor armed on (finding 4). **Since then:** a ChatML template that writes `<|tool_call_start|>` keeps its native turns and supports no tools, so nothing Hermes-shaped is prompted, parsed or constrained; `--chat-template jinja` renders its own tool list, with calls returned as text |
| Olmo Hybrid | olmo-hybrid-7b + `allenai/Olmo-Hybrid-7B` @ `4f1cc566f9` | chatml (vocab fallback) | not meaningful | the released checkpoint ships no chat template at all; it resolves to chatml only through the vocab fallback, so any tool behaviour is goinfer's guess, not the model's trained format |
| Granite-4.0-H | granite-hf, granite-4.0-h-tiny Q8_0 | none | none | template (in `chat_template.jinja`, read since finding 1's fix) not recognised: Hermes-style `<tools>` inside `<|start_of_role|>` turns — needs its own renderer |
| Laguna | laguna-xs2, laguna-xs21 (HF, GGUF) | none | none | template not recognised (xs2's is in `chat_template.jinja`, read since finding 1's fix) |
| Command-R, Command-R7B | aya-expanse-8b, command-r7b | none | none | list-form `chat_template` (named templates) is ignored by design (finding 2) |
| DeepSeek-V2 | deepseek-v2-lite (HF, GGUF) | none | none | template not recognised. **Since then:** DeepSeek-V3's released template (and V2.5's, the same form) resolves to `deepseek_v3`, constrained; V2-Lite's own template has no tool form and is still not recognised |
| GLM-4.5/4.6 | GLM-4.5-Air Q2_K | none | none | template not recognised. **Since then:** GLM-4.5's released template resolves to `glm45`, parsed only |
| Llama 4 | Llama-4-Scout GGUF | none | none | template not recognised. **Since then:** the first release's template resolves to `llama4`, constrained; the later one still has no tools (finding 7) |
| Phi-3 / Phi-4 | Phi-3-mini-4k Q4 GGUF | none | none | template not recognised at the census. **Since then:** recognised as `phi3` / `phi3_orig`, still no tools; phi-4 as `phi4` and Phi-4-mini as `phi4_mini` (finding 6) |
| Ministral 3 | ministral3-3b-bf16 | none | none | local copy has no template; the released one routes to `ministral` (no tools). **Since then:** the released template has tools, constrained; a copy without a template still has none |
| Mistral | mistral-7b-instruct-v0.1 Q4_K_M | none | none | v0.1 has no tool form; v0.3 (`[TOOL_CALLS]`) would be constrained — no v0.3 checkpoint here |
| DeepSeek-V3, Kimi K2, Ling 3.0, GPT-2, InternLM2, Qwen3-VL, Spark-X2.5, Mixtral | — | not checked | — | no local checkpoint with a loadable tokenizer.json/GGUF template |

**What can be claimed.** A tool call cannot be malformed or name an unsupplied tool on the **Qwen families** (Qwen2 through Qwen3.8,
MoE and VL variants, plus Qwen4 under `--tool-format hermes`), **Nemotron-3-Nano**, **Mellum2**, **Granite 4.2**, **Mistral v0.3**, **Ministral 3**, **Gemma 4**, **gpt-oss**
(Harmony), **DeepSeek-V2.5 / DeepSeek-V3** and **Phi-4-mini**, under `required`/named choice and from the call opener under `auto`; and
on **Llama 3.x** and **Llama 4** (its first-release JSON template) under `required`/named choice and under `auto` when the reply begins
as a call. **Qwen4** (at its default `--tool-format auto` XML form), **GLM-4.5**, **Muse Glimmer 1.5**, **Flint**, **Inkling 2**, and ChatML under `-tool-format template` are **parsed only** (no
call grammar; forced choices are checked after generation). Live call-arming, schema-validity and abstention rates are measured across
Qwen2.5/Qwen3/Qwen3.5/Qwen3.6/Qwen4, Gemma 4, gpt-oss, Mellum2.1, Granite 4.2, Nemotron-3-Nano, Llama 3.2, Inkling 2 (`Q8_0` and
`UD-Q2_K_XL`) and Muse Glimmer 1.5 ([`tool-union-2026-09-24.md`](measurements/tool-union-2026-09-24.md),
[`tool-renderer-live-2026-12-27.md`](measurements/tool-renderer-live-2026-12-27.md)); DeepSeek-V3, Ministral 3, Phi-4-mini and Llama 4
have no local checkpoint run and remain verified against their released templates and parsers (`chat/call_grammar_test.go`,
`chat/ministral3_phi4_test.go`).

## Findings

1. **`chat_template.jinja` was never read — FIXED 2026-09-24.** Recent `transformers` saves the template as a separate
   `chat_template.jinja` beside `tokenizer_config.json`; the byte-level tokenizer loader read only the config's `chat_template` key, so
   such a checkpoint fell through to the vocab fallback or to raw completion, and a released SmolLM3/Olmo 3 shipped that way would have
   bypassed the M-36 fingerprints. `readTokenizerConfig` now falls back to the file (the key still wins when both exist; the no-sibling
   `.giw` mode still reads nothing — `tokenizer/chat_template_jinja_test.go`). Re-running this census after the fix changed exactly one
   resolution: mellum2-unq chatml → mellum2. Granite-4.0-H and Laguna XS.2 now reach `chat.Detect` with their template, and it is not
   recognised, so they stay on raw completion. SentencePiece-mode HF tokenizers (Gemma) never read a template from the config at all;
   they resolve through the vocab fallback, which is correct for them, and are unchanged.
2. **List-form `chat_template` is ignored** (Cohere's named `default` / `tool_use` / `rag` templates) — a documented choice in
   `tokenizer/bytelevel.go`, recorded here because it is why both Command-R families have no chat template at all.
3. Several GGUF templates are not recognised by any fingerprint (DeepSeek-V2, GLM-4.5, Llama 4, Phi-3, Granite-4.0-H, Nemotron-Nano
   9B): raw completion, no tools. Phi-3 is recognised since (`phi3`, `phi3_orig`), still without tools.
4. **LFM2.5 advertises tools in a format it does not use.** `chat.Detect` routes its template to chatml (the turn markers match), so
   `SupportsTools` is true and tool definitions are rendered Hermes-style, but the model's trained call syntax is
   `<|tool_call_start|>[name(arg=…)]<|tool_call_end|>`. Its calls are therefore not parsed as calls, and the union never arms.
   Pre-existing (not introduced by T1); needs an LFM2 renderer — or, until one exists, a fingerprint that keeps chatml turns but
   reports no tool support, so a harness is told the truth. Recorded, not fixed (2026-09-24 scope).
5. **Two census rows were wrong from pruned local copies.** SmolLM3 and Olmo 3 read as "constrained" from local checkpoints that
   carried no template; their released templates are declined by `chat.Detect`, as M-36 intends. Corrected above by fetching each
   released template at the revision the local copy was downloaded from.
6. **Phi-4, Ministral 3 and Gemma 3, read from their released templates (2026-12-17).**
   - `microsoft/phi-4` @ `2db69c1c3e` writes `<|im_start|>ROLE<|im_sep|>` turns and defines no tools. It had resolved to chatml, which
     writes a newline where the template writes `<|im_sep|>` and offered Hermes tools; it now has its own renderer, without tools.
     Any other `<|im_sep|>` template (Phi-4-reasoning's writes its own system prompt) is not recognised, so the Jinja engine renders it.
   - `microsoft/Phi-4-mini-instruct` @ `cfbefacb99` puts the system message's `tools` text between `<|tool|>` and `<|/tool|>`; the model
     card gives that text as a JSON list of `name`, `description` and `parameters`. Neither says how the model writes a call. The form
     goinfer parses and constrains, `<|tool_call|>[{"name", "arguments"}]<|/tool_call|>`, is the reply recorded in Microsoft's own
     `PhiCookBook` notebook (`Phi_4_mini_multiagent.ipynb`), in tokens the model's vocabulary holds. The `functools[…]` form other
     servers parse is one their own prompt asks for. goinfer sends each tool's JSON Schema as `parameters`, where the card's example has
     a flat map of properties.
   - `mistralai/Ministral-3-8B-Instruct-2512` @ `d2ff65a33f` defines its tools and calls in full. Mistral Small 3.1 and 3.2 share its
     turns and not its call form, so they keep the turns and have no tools.
   - Gemma 3's released template (`gemma-3-4b-it`) reads no `tools` and writes no call, so goinfer offers none.

   No checkpoint of these families was run for this: the renderers are held to the released templates under the Jinja engine, and the
   call grammars to their own parsers (`chat/ministral3_phi4_test.go`). How often each model writes a usable call is not measured.
7. **Gemma 4, gpt-oss and Llama 4 (2026-12-18).**
   - Gemma 4's and gpt-oss's own call markup is now held by a grammar (`constrain.BareKeyToolCallsGrammar`,
     `constrain.NamedToolCallsGrammar`). On both, `auto` with a single tool keeps the choice to answer in prose, as it does with
     several; DeepSeek-V3, Ministral 3 and Phi-4-mini now do the same.
   - A gpt-oss call forced from the first token is written without an analysis message, as a forced call on every thinking family
     is written with thinking off. Under `auto` the model reasons first as before.
   - Llama 4 has two released templates. The first (the copy in `unsloth/Llama-4-Scout-17B-16E-Instruct` @ `2ba6e9e4f1`) asks for
     `{"name", "parameters"}` JSON calls and resolves to `llama4`. The later one (same repository @ `88f4013349`) asks for
     `[name(key="value")]` calls, which goinfer does not parse: it stays on the Jinja engine, with calls returned as text.
     `--chat-template llama4` renders such a checkpoint with the first template, and so constrains its calls. Meta's own
     repository is gated; the copies above were not compared with it.

   No checkpoint was run for Llama 4: the Llama 4 renderer is held to the released template under the Jinja engine, and each grammar
   to the family's own parser (`chat/call_grammar_test.go`). Gemma 4 and gpt-oss were subsequently measured live in finding 8.
8. **Live renderer coverage probe across 14 checkpoints (2026-12-27).** [`tool-renderer-live-2026-12-27.md`](measurements/tool-renderer-live-2026-12-27.md)
   (`cmd/repotool/tool_call_probe.go:runToolCallProbe`, 20 greedy single-turn coding-agent prompts — 18 tool tasks across `grep`, `glob`,
   `read` and `write_note` with typed integer/boolean/enum fields plus 2 explicit `NoTool` abstentions — run under both `auto` and
   `required` on an RTX 2070 SUPER, 8 GB):
   - **Zero schema violations across every constrained cell:** `0 / 180` `schema_invalid` calls under `required` and `0 / 145` among
     attempted `auto` calls across `gemma4` (E2B and E4B `Q4_0`: both `18/18` on-target `auto` & `required`, `2/2` abstain), `harmony`
     (`gpt-oss-20b` `MXFP4`: `18/18` schema-valid, `16/18` on-target `auto` & `required`, `2/2` abstain), `mellum2` (`Mellum2.1-12B-A2.5B`
     `Q4_K_M`: `18/18` schema-valid, `17/18` on-target `auto` & `required`, `2/2` abstain), `chatml` (`Qwen3-8B` `18/18`, `Qwen3.5-9B`
     `15/18` on-target / `18/18` schema-valid, `Qwen3.6-35B-A3B` `17/18` `auto` & `18/18` `required`, `Nemotron-3-Nano-30B-A3B` `18/18`
     on-target with `0/2` `auto` abstention, `Granite-4.2-3B` `3/18` attempted under `auto` vs `18/18` schema-valid under `required`),
     and `llama3` (`Llama-3.2-1B`: `0/18` parsed under `auto` with a system prompt due to `16/18` prose-prefixed or non-`name`-first
     JSON replies, vs `18/18` schema-valid under `required`).
   - **Parsed-only (`post-check`) checkpoints:** `Qwen4-35B-A3B` `Q4_K_M` (`qwen4` default XML form, `chat/qwen4.go:Qwen4`),
     `Muse-Glimmer-1.5-30B` `INT4-Q4_K` (`muse_glimmer`), and `Inkling-2-Mini` `Q8_0` (`inkling2`) each produced `18/18` schema-valid
     calls (`17/18` on-target) under both `auto` and `required` with `2/2` abstention; 2-bit `Inkling-2-Mini` `UD-Q2_K_XL` (`1.34 GiB`
     resident dense + native 2-bit experts vs `14.15 GiB` for `Q8_0`) kept `18/18` schema-valid and `2/2` abstention (`16/18` on-target).
