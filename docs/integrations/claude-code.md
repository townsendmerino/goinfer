# Claude Code → goinfer

Claude Code speaks the Anthropic Messages API (`/v1/messages`). Its first turn with its built-in
tools is roughly 20,000 tokens, so start `goinfer-serve` with `-ctx 32768` where memory allows,
check the checkpoint with `goinfer-serve check`, and let `connect` write the configuration:

```bash
goinfer-serve -model coder=~/models/qwen2.5-7b-instruct-q4_k_m.gguf \
  -quant int4 -backend cuda -ctx 32768
goinfer-serve check
goinfer-serve connect claude-code -write
claude
```

`goinfer-serve connect claude-code` probes `/v1/models` for the window the server really serves, checks that
Claude Code's first request fits it, and prints the `env` block. `-write` patches project-local
`.claude/settings.local.json` by default (pass `-global` for `~/.claude/settings.json`, or `-file <path>`),
keeping your other settings; `goinfer-serve connect claude-code -undo` (add `-global` if written there) restores
the original file byte for byte. Non-loopback binds refuse to start without `-api-key`.

**The small/fast model is the served model's fast alias.** The server also answers to `<model>-fast`: the same weights, thinking
off and nothing else different. `connect` points `ANTHROPIC_DEFAULT_HAIKU_MODEL` and
`ANTHROPIC_SMALL_FAST_MODEL` at it, so the session title and Claude Code's other small requests stop spending seconds of GPU time
thinking; the main model's settings and every other slot stay the served model. A server without the alias, or started with
`-fast-alias=false`, gets the old settings, every slot the served model.

**It names the served model in every other model slot Claude Code reads**, so a subagent, the `opus`/`sonnet`/`haiku`/`fable`
aliases, `opusplan` and background work all reach a model the server serves. The slots are the ones Claude Code's
[model configuration](https://code.claude.com/docs/en/model-config#environment-variables) and
[environment variables](https://code.claude.com/docs/en/env-vars) pages list: `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_MODEL`,
`ANTHROPIC_DEFAULT_FABLE_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`,
`ANTHROPIC_DEFAULT_HAIKU_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL`, and the deprecated `ANTHROPIC_SMALL_FAST_MODEL`. A slot left
unset resolves to an Anthropic model id (`claude-sonnet-5-5` for a subagent that asks for `sonnet`), which the server answers
with 404. It also sets `CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1`, so a subagent whose definition names a model of its own
(a full Anthropic id, or `inherit`) runs on the served model too. **That override needs Claude Code 2.1.257 or later**; an
older version ignores it, and such a subagent still asks for its own model and gets 404.

**It also sets `CLAUDE_CODE_ATTRIBUTION_HEADER=0`, because Claude Code opens its system prompt with a per-conversation hash at
token 22, which stops two conversations sharing their roughly 18,000-token preamble** (with it, two conversations share 22
tokens; without it, 18,213 of about 20,154: [the measurement](../measurements/kv0-traffic-2026-10-13.md)). The server does not
rewrite that line; whether to send it is the client's choice, and if you set the environment by hand, add the variable as shown below.

**Claude Code 2.1.268 and later need `-ctx 32768` (unless running `claude --bare`).**
Traced that day ([the record](../measurements/integration-harness-2026-10/claude-code-census-2026-10-12.md)):

- It sends a `system` message inside the conversation on every turn. An older goinfer answers 400 to it
  (`role must be "user" or "assistant", got "system"`), so no turn completes.
- Its first request, with its 24 built-in tools, is **19,692 tokens**: over `-ctx 16384`. Start the server with
  `-ctx 32768` where memory allows. `claude --bare` sends 3 tools and 1,063 tokens, and fits anywhere.
- Set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the window the server serves (its `/v1/models` `context_window`). An
  unrecognised model name is otherwise assumed to have 200,000 tokens (Claude Code's documentation; the variable's
  effect on compaction is not traced here).
- Background work (the session title) goes to `ANTHROPIC_DEFAULT_HAIKU_MODEL`, and a subagent to the alias it asks for or
  to `CLAUDE_CODE_SUBAGENT_MODEL`: set every slot `connect` sets (above), or those requests name a model the server does not
  serve. `connect` points the Haiku slot at the server's `<model>-fast` alias. With two models loaded
  (`-model main=... -model fast=...`), you can point it at the small one instead.
- `--bare` reads `ANTHROPIC_API_KEY`, not `ANTHROPIC_AUTH_TOKEN`.

```bash
goinfer-serve -model coder=~/models/qwen2.5-7b-instruct-q4_k_m.gguf -quant int4 -backend cuda -ctx 32768

ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=goinfer ANTHROPIC_MODEL=coder \
ANTHROPIC_DEFAULT_HAIKU_MODEL=coder-fast CLAUDE_CODE_SUBAGENT_MODEL=coder CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1 \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192 CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

Whether an 8 GB card holds a 7B at `-ctx 32768` is not measured here; the numbers below are the 2026-09-02 run at 16384,
with a synthetic 25-tool turn of 2,293 tokens, not the real client's request.

**Claude Code compacts on its own, and `connect` sizes its output cap for that.** Claude Code applies
`CLAUDE_CODE_MAX_CONTEXT_TOKENS` only to a model id it cannot resolve to a Claude model and that carries no `[1m]`
([Claude Code's model configuration](https://code.claude.com/docs/en/model-config#correct-the-window-for-a-gateway-or-custom-model-id)),
so serve the model under a name without `claude-` in it; `connect` warns about one that has it. Claude Code then compacts
once its context plus its output cap (`CLAUDE_CODE_MAX_OUTPUT_TOKENS`) reaches that window, and nothing it documents
moves that point later at a small window: `CLAUDE_CODE_AUTO_COMPACT_WINDOW` accepts 100,000 and up, and
`CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` can only lower it. At `-ctx 28672`, with a 7,168-token cap, it compacted after every
file read and stopped on "Autocompact is thrashing"
([the record](../measurements/integration-harness-2026-10/i3-night-2026-10-13.md)). So `connect claude-code` writes the
cap as what the window leaves beside the first request (the 20,199 tokens it prints) and a 2,048-token margin, at most
8,192: 6,425 at `-ctx 28672`, 8,192 at `-ctx 32768`. A longer reply is cut off at the cap. When the cap comes out under
4,096 it warns and names `-ctx 26343`, or says the model cannot hold the first request when its own maximum context
(`/v1/models` `max_positions`) is smaller.

## What passed, and the numbers

**Model class:** Qwen2.5-**7B**-Instruct q4 → int4, CUDA-resident. A model that can hold an
agent loop is the requirement, not just a context window: it must emit a tool call *and then
answer from the result*. A 1.5B re-calls the same tool forever, which looks like a server bug
and is not one.

| | measured |
|---|---|
| tool loop (`glob` → `read` → answer) | **3 turns, 2.83 s**, correct answer, ends `stop_reason: end_turn` |
| streamed tool call event order | `message_start → ping → content_block_start → content_block_delta → content_block_stop → message_delta → message_stop` (no `[DONE]`) |
| `usage` on a **streamed tool call** | present (this was M-26; it used to appear on the plain text stream only) |
| **TTFT, realistic agent turn (cold)** | **8.85 s** for a 2,293-token turn (25 tool schemas + a 3.5 KB system prompt) ≈ **259 tok/s prefill** |
| TTFT, the same turn once warm | **0.42–0.58 s** (prefix reuse; see below) |
| TTFT, small turn (2 schemas) | 0.89 s |

Provenance: RTX 2070 SUPER, NVIDIA driver 595.91.07, `-quant int4 -backend cuda`, greedy,
warm, `/v1/messages` non-streaming for the loop and streaming for the event/usage rows;
turn size from this server's own `/v1/messages/count_tokens`.

## What to expect, and what will bite

**Turn 1 is cold; turns 2+ are not.** A resident model now reuses the part of the prompt
already in its GPU KV and prefills only what changed, which is what an agent loop mostly adds
(one tool call plus one tool result). Same box, same 25-schema turn, identical answers:

| turn | without reuse | with reuse |
|---|---|---|
| 1 (cold) | 8.86 s | 8.80 s |
| 2 | 9.01 s | **0.58 s** |
| 3 | 9.13 s | **0.42 s** |
| whole loop | 27.00 s | **9.82 s** |

Note the shape as much as the ratio: without reuse the per-turn cost *grows* with the
conversation; with it, the cost tracks what you actually added. `GOINFER_NO_RESIDENT_REUSE=1`
turns it off.

Reuse stops at the first token where the prompt diverges from what a cached slot holds (for example,
editing an earlier message). Since 2026-09-27 the server keeps multiple KV slots per model (`--kv-sessions`,
default 4 on CPU and CUDA, 2 on Metal) and shares common prefixes across slots (`--kv-share on`, plus CUDA
host prefix snapshots), so interleaved conversations keep their own history warm — and with
`CLAUDE_CODE_ATTRIBUTION_HEADER=0`, a new conversation reuses the ~18,213-token system and tool preamble
already computed in another slot.

**Tool calls on a ChatML-template model (Qwen2.5 above) cannot be malformed and cannot name a tool
you did not send**, with any number of tools: `tool_choice: "any"` forces a call to one of them, and
`auto` constrains a call from the moment the model starts one, while still letting it answer in prose
(`docs/server.md`, "What `tool_choice` actually constrains"; `docs/tool-call-coverage.md` lists which
families this holds for). Two items this page used to list as known-open are closed: N-18 (`any` with
2+ tools did not force a call — closed 2026-09-24) and M-20 (Gemma-4's tool rendering — fixed
2026-09-02, `0e7a5956`). Gemma 4's own call syntax is grammar-constrained too since 2026-12-18
(`docs/tool-call-coverage.md`).

`cache_control` and `metadata` are accepted and ignored. `thinking` is honoured for a model whose chat template has a
thinking control (Qwen3, Qwen3.5, Gemma 4 — `docs/server.md`, "Reasoning models (thinking)"): with `enabled` or
`adaptive` the reply carries a `thinking` content block (empty `signature`) before the text, and with no `thinking` field
the reasoning is dropped and only text is returned. **Smoke-tested with Claude Code 2.1.284 (2026-09-30)** against the Qwen3.5-0.8B: it parses the thinking stream, accepts the
empty signature, and in a tool loop replays the thinking blocks with every turn; serve renders them into the prompt the way the
model's own template would (kept for the loop in progress, dropped before the last query) and answers 200. The test model could
not use tools reliably, so the loop itself was poor — a model-quality limit, not the protocol. If you would rather not have
thinking, send `thinking: {"type": "disabled"}` or start serve with `-thinking off`.

## Which listed model actually tool-calls under a real agent

In an early [cold-user run](../measurements/cold-user-2026-09-06-nobara-pc.md) (R11), `serve check`'s "tools, OpenAI" row
passed against a server running a 1.5B model — and a real agent (opencode) driving that exact
server then printed a fake JSON tool call as prose, twice, instead of a real one. The gap is
schema SIZE: a minimal one-tool schema is not what a real agent sends. `check` now has a second
row, "tools, harness-scale" (a dozen tools with nested parameters, the shape opencode's own
"build" agent sends), specifically to predict this before an operator hits it.

**Measured, not guessed** — `goinfer-chat models`' `tools:` line records each registry
checkpoint's result from that row (2026-09-07, on an RTX 2070 SUPER, 8 GB):

- `qwen2.5-coder-0.5b` — minimal schema: ok; harness-scale: **skip**, too small.
- `phi3-mini-4k`, `granite-4.0-h-tiny`, `gpt-oss-20b` — not yet run against the harness-scale
  row; `goinfer-chat models` says so plainly rather than guessing.

The closest existing evidence for a model class that DOES hold up is this page's own table
above, from a different measurement pass (2026-09-02, a 25-tool-schema agent loop, not this
registry's checkpoints): **Qwen2.5-7B-Instruct** completed a real `glob → read → answer` tool
loop; the same run's own note is blunt about the size that does not: "A 1.5B re-calls the same
tool forever, which looks like a server bug and is not one." Until a registry entry at that
class is run through `serve check`'s harness-scale row specifically, treat 7B-and-up as the
size to reach for behind a real agent, and the registry's small checkpoints (0.5B currently
measured, ~3-4B untested) as demo-scale: they answer directly, and skip rather than hallucinate
a tool call, under a schema shaped like a real one.
