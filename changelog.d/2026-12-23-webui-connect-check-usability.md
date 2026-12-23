- **Embedded web UI (`-web`), `goinfer-serve connect`, and `goinfer-serve check` usability fixes.** `connect claude-code`
  now defaults to project-local .claude/settings.local.json (matching `connect opencode`), with `-global` selecting
  `~/.claude/settings.json`; restore records and backups live under the user cache directory instead of leaving
  `.goinfer-backup` and `.goinfer-restore.json` files in working trees (legacy sibling restore files remain readable),
  and `-undo` restores or removes only the keys `connect` touched so later edits to unrelated settings are kept.
  `connect` also accepts flags before `<agent>`, defaults `-api-key` to `GOINFER_API_KEY`, exits `0` on `-h` / `--help`,
  and explains how to load a model when probing an empty server. `goinfer-serve check` now filters `/v1/models` default
  target discovery to generative models so mixed `--model` + `--embed-model` servers never pick an embedding encoder
  ahead of a chat model (`--embed-model`-only servers cleanly skip generative rows), accepts flags after `[url]`, exits
  `0` on `-h` / `--help`, and removes internal shorthand from usage and failure lines. In `-web`, loading a pulled
  multimodal safetensors checkpoint directory now discovers and attaches its vision or audio tower (`vision: true`),
  list/search/pull requests forward any server-configured HuggingFace token, background title generation targets
  `fast_model` with thinking disabled and `X-Goinfer-KV-Read-Only: 1`, `GET /v1/jobs/{id}` returns split
  `reasoning_content` so `resumeJob` preserves `<think>` blocks, Temperature may be left blank for the model default,
  Max tokens defaults to `2048`, streaming stops hijacking scroll position when reading upward, dormant resident models
  show a `dormant` badge, zero-model servers show an empty-state prompt, and tablist ARIA roles plus `#repo` keyboard
  navigation are wired.
