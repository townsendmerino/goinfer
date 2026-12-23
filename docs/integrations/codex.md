# Codex CLI → goinfer

Codex speaks the OpenAI Responses API, so it reaches goinfer on `/v1/responses`. With the server running,
`goinfer-serve connect codex` asks the server for its real context window and builds the Codex settings that match
it: the served model, `model_context_window`, `model_auto_compact_token_limit` and the `goinfer` provider.

## Start a server that holds Codex's first request

Codex 0.162.1's first request is **5,850 tokens** under the Qwen2.5 tokenizer: its agent instructions and 9 tools,
of which goinfer drops 2. The size comes from a recorded first request (2026-10-12); see the
[first-request census](../measurements/integration-harness-2026-10/harness-census-2026-10-12.md) for the setup and
the other harnesses. Sizes move by a few percent on another model family.

Use a checkpoint that can hold a tool loop — [Picking a model](opencode.md#picking-a-model) has the measured one —
and a window that leaves a quarter to spare:

```bash
goinfer-serve -model coder=~/models/qwen2.5-7b-instruct-q4_k_m.gguf -quant int4 -backend cuda -ctx 8192
```

`connect` calls a window **viable** when the first request plus a quarter of it fits. For Codex that is **7,312
tokens or more**. A window larger than 5,850 but under 7,312 is **marginal**: the first request fits, but the
session will compact almost at once. At 5,850 or less it is **not viable**: the first request alone is larger than
the window.

## Write the configuration

With the server running:

```bash
goinfer-serve connect codex          # prints the settings and the fit verdict; writes nothing
goinfer-serve connect codex -write   # patches the file in place
```

`connect codex` uses `$CODEX_HOME/config.toml` when `CODEX_HOME` is set, otherwise `~/.codex/config.toml`
(`internal/app/connect/connect.go:harnesses`). `-write` edits the file as text: it sets the top-level keys above
the first table, replaces an existing `[model_providers.goinfer]` table, and keeps comments, `approval_policy`,
profiles, `mcp_servers` and other tables as they are. `connect codex -undo` restores the file byte for byte, or
removes it when `-write` created it. It refuses when the file changed after `-write`, unless you add `-force`.
`-undo` does not need a running server.

Flags (`internal/app/connect/connect.go:Run`): `-model <id>` when the server serves more than one generative model,
`-api-key <token>` when `goinfer-serve` was started with `-api-key`, `-file <path>` for a file other than the
default, and an optional server URL (`goinfer-serve connect codex http://127.0.0.1:8080 -write`).

A `config.toml` that `connect codex -write` wrote at `-ctx 16384` and `-model coder` holds:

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

Then export the key `connect` printed and start Codex:

```bash
export GOINFER_API_KEY=goinfer   # the key `connect` printed; "goinfer" when the server has no -api-key
codex
```

Codex reads the key from the environment through `env_key = "GOINFER_API_KEY"`; the key is not stored in
`config.toml`.

## Why these fields

- **`wire_api = "responses"`** makes Codex use `/v1/responses` with the Responses wire shape. Codex treats
  `wire_api = "chat"` as a configuration error, so the chat route is not an option for Codex CLI.
- **`model_context_window`** is the window the server reported in `/v1/models`, not the checkpoint's maximum.
  `connect` reads it from the running server, so the value matches the server's current `-ctx`.
- **`model_auto_compact_token_limit`** is the window minus the output limit, where the output limit is a quarter of
  the window, at least 1,024 and at most 8,192 (`internal/app/connect/connect.go:OutputLimit`). Codex sends no
  output cap of its own, and `/v1/responses` gives a request with no cap that same limit. Setting the compact limit
  to the window minus the output limit leaves room for the reply and makes Codex compact before the conversation
  overflows the window.

When the window cannot hold the first request, `connect` prints **not viable in this window** and
`connect codex -write` does not write the file: it names the `-ctx` to restart `goinfer-serve` with (**7312** or
more for Codex) and returns 1. `-force` writes the config anyway; the first request is still larger than the
window.

## See also

- [First-request census, 2026-10-12](../measurements/integration-harness-2026-10/harness-census-2026-10-12.md):
  Codex 0.162.1 sends 5,850 tokens and 9 tools (2 dropped), no `instructions` field, two `developer` messages, and
  no output cap.
- [Claude Code](claude-code.md) · [opencode](opencode.md) · [jevx and TypeSafe's SDKs](typesafe-jevx.md)
