# Codex → goinfer

OpenAI's Codex CLI speaks the OpenAI Responses API (`POST /v1/responses`), configured through
`~/.codex/config.toml` (or `$CODEX_HOME/config.toml`). Codex's first request is **5,850 tokens**
under the Qwen2.5 tokenizer (Codex 0.162.1, [first-request census](../measurements/integration-harness-2026-10/harness-census-2026-10-12.md)),
so a `-ctx 16384` server holds it comfortably.

```bash
goinfer-serve -model coder=~/models/qwen2.5-7b-instruct-q4_k_m.gguf -ctx 16384
goinfer-serve check
goinfer-serve connect codex -write
export GOINFER_API_KEY=goinfer
codex
```

## Configure with `connect codex`

With `goinfer-serve` running, `goinfer-serve connect codex` reads `/v1/models`, checks that
Codex's first request fits the served `context_window`, and prints the TOML configuration.

- **`goinfer-serve connect codex -write`** patches `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`,
  or `-file <path>`) in place while preserving unrelated tables and comments, and saves a backup
  beside it. If the served window cannot hold Codex's first request, `-write` refuses unless
  `-force` is given.
- **`goinfer-serve connect codex -undo`** restores `config.toml` byte for byte to what was there
  before the first `-write` (refusing if the file was hand-edited afterwards, unless `-force`).
- If the server serves more than one generative model, pick one with `-model <id>`; if the server
  was started with `-api-key`, pass `-api-key <secret>` and export the same value in `GOINFER_API_KEY`.

For a model served as `coder` at `-ctx 16384`, `connect codex` writes:

```toml
model = "coder"
model_provider = "goinfer"
model_context_window = 16384
model_auto_compact_token_limit = 12288

[model_providers.goinfer]
name = "goinfer"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
env_key = "GOINFER_API_KEY"
```

- **`wire_api = "responses"` is required:** Codex rejects `"chat"` as a configuration error.
- **`GOINFER_API_KEY` must be non-empty in Codex's environment:** Codex reads the key from the
  environment variable `env_key` names and refuses an empty value. When `goinfer-serve` runs on
  loopback with no `-api-key`, any string (such as `export GOINFER_API_KEY=goinfer`) works.
- **Compaction and output budget:** Codex sends no `max_output_tokens` on `/v1/responses`. Both
  `connect` and `/v1/responses` reserve a quarter of the window for output (at least `1,024` and
  at most `8,192` tokens), and `model_auto_compact_token_limit` is set to `window - output_limit`
  (`12288` at `16384`) so Codex compacts before a reply can hit the window ceiling.

## How `/v1/responses` handles Codex turns

- **Leading `developer` messages:** Codex sends no top-level `instructions` field; instead it opens
  `input` with two `developer` messages (agent instructions and skills) followed by two `user`
  messages. `goinfer-serve` joins leading `developer` and `system` messages in order into the
  system prompt ([server.md](../server.md)).
- **Tool definitions:** Function tools (`exec_command`, `write_stdin`, and the rest of Codex's
  function surface) are grammar-constrained on checkpoints whose chat template has a call grammar
  ([tool-call-coverage.md](../tool-call-coverage.md)). Non-function tool types that local models do
  not execute (`web_search`, `namespace`, `custom`, `tool_search`) are omitted from the prompt and
  listed in the `X-Goinfer-Tools-Dropped` response header.
- **Reasoning items and warm-KV reuse:** Codex requests `include: ["reasoning.encrypted_content"]`
  and echoes prior `reasoning` items on every turn. `goinfer-serve` packs the reply's reasoning
  and HMAC-signed generated token IDs into `encrypted_content` (`-ids-key-file` keeps them valid
  across server restarts), so echoed turns reproduce the exact token sequence already sitting in
  the KV cache rather than drifting on re-tokenization ([server.md](../server.md)).

## What was measured, and picking a checkpoint

Run `goinfer-serve check` before starting a Codex session — in particular check `tools, selection`
and `tools, agent request` ([opencode model table](opencode.md#picking-a-model)).

In the graded [I3 harness matrix](../measurements/integration-harness-2026-10/i3-night-2026-10-13.md)
(2026-10-13 to 2026-10-15, on an RTX 2070 SUPER, 8 GB, CUDA, `-ctx 16384`, Codex 0.162.1), every
session completed cleanly at the protocol and compaction layer (zero HTTP errors or unhandled
overflows), while smaller checkpoints were capability-limited on multi-step edits: Qwen3-4B (`int4`)
and Mellum2.1-thinking (`int4` with expert caching) each passed 2 to 3 of 5 coding tasks per
5-task pass (graded `fragile`). Reach for a 7B-or-larger tool-capable checkpoint that passes
`goinfer-serve check` (`Qwen2.5-7B-Instruct` `q4_k_m` on an 8 GB card or larger).
